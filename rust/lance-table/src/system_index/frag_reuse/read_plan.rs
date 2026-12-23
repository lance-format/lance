// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! How a query reads the segments of one logical index under a fragment reuse
//! history: directly, through a translation of their stored addresses, or not
//! at all.
//!
//! Everything here is a pure function of a [`FragReuseLedger`] and a
//! [`ReadContext`]; mapping payloads are reached only through the caller's
//! reader in [`FragReuseLedger::translate`].

use std::collections::{BTreeMap, HashMap};
use std::future::Future;

use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use roaring::RoaringBitmap;

use super::ledger::FragReuseLedger;

/// The snapshot a history is read against.
#[derive(Clone, Copy, Debug)]
pub struct ReadContext<'a> {
    /// The `dataset_version` of the FRI entry. Every tagged transition was
    /// built on a version no later than this, so a segment built after it has
    /// seen every tagged transition.
    pub entry_version: u64,
    /// The fragments of the snapshot.
    pub live_fragments: &'a RoaringBitmap,
}

/// What planning needs to know about one segment.
#[derive(Clone, Copy, Debug)]
pub struct SegmentSummary<'a> {
    /// The stored fragment bitmap in the manifest.
    pub fragment_bitmap: Option<&'a RoaringBitmap>,
    /// The version whose data the segment reflects.
    pub dataset_version: u64,
    /// Whether this build can translate the stored addresses. Consulted only
    /// for a segment that is not caught up, so callers may skip probing it for
    /// one that is.
    pub translatable: bool,
}

/// How a query reads one segment.
#[derive(Clone, Debug, PartialEq)]
pub enum ReadPlan {
    /// The stored addresses are current: read them as they are.
    Direct {
        /// Live fragments this segment answers for.
        coverage: RoaringBitmap,
    },
    /// The stored addresses predate some transition and are translated. The
    /// coverage may be empty; the segment still takes part in its group.
    Translate(TranslationPlan),
    /// This build cannot read the segment: it is left out of its group.
    Excluded,
}

/// One segment's translation inputs, from the coverage backtrack.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranslationPlan {
    /// Live fragments this segment answers for in the current snapshot.
    pub coverage: RoaringBitmap,
    /// Fragments directly covered by other group members; translated paths
    /// entering them belong to those siblings.
    pub excluded: RoaringBitmap,
    /// Positions (in ledger order) of the transitions this segment's rows
    /// pass through on their way to `coverage`: every transition whose
    /// resolved contributors include this segment.
    pub path: Vec<usize>,
}

/// Which stored rows a committed segment may translate: those starting in its
/// stored bitmap or in a descendant of it, or passing through it on the way.
/// Writers that merge segments store translated addresses under the union of
/// the sources' stored bitmaps, so a row may start at a descendant.
///
/// Descendant membership admits a row stored at a descendant fragment without
/// proving it originated from this segment's own source; it exists to keep
/// segments written by merges of earlier versions readable.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentOwnership {
    /// The segment's stored bitmap in the manifest.
    stored: RoaringBitmap,
    /// Every fragment reachable from `stored` through retained transitions.
    descendants: RoaringBitmap,
}

impl SegmentOwnership {
    /// The segment's stored bitmap in the manifest.
    pub fn stored(&self) -> &RoaringBitmap {
        &self.stored
    }

    /// Every fragment a row of the segment may be stored at.
    pub fn admitted(&self) -> RoaringBitmap {
        &self.stored | &self.descendants
    }

    pub fn serialized_size(&self) -> usize {
        self.stored.serialized_size() + self.descendants.serialized_size()
    }
}

impl FragReuseLedger {
    /// Whether `segment`'s stored addresses are current. A segment is caught
    /// up with a transition its bitmap does not name, or with one whose
    /// destinations it names and was built after the history entry. A lifted
    /// legacy transition's own stamp is not trusted: released writers stamped
    /// a deferred compaction with the version it read, which can predate an
    /// index that still holds the sources' addresses.
    ///
    /// A transition the bitmap names is checked even when only its
    /// destinations are named: metadata written by earlier versions can
    /// project coverage onto destinations while the stored addresses are
    /// still the sources'. While the history carries transitions this build
    /// cannot interpret, nothing is caught up: a dropped transition leaves no
    /// record of which fragments it touched.
    pub fn is_caught_up(&self, context: &ReadContext<'_>, segment: &SegmentSummary<'_>) -> bool {
        if self.has_unsupported_transitions() {
            return false;
        }
        let Some(bitmap) = segment.fragment_bitmap else {
            return false;
        };
        let built_after_entry = segment.dataset_version > context.entry_version;
        // A fragment a retained transition retired cannot have been read by a
        // build after it, whatever the stamp says, so the bitmap is not one
        // the build wrote. One deleted outright leaves no transition and only
        // drops out of coverage.
        bitmap.iter().all(|fragment| {
            self.consumer(fragment).is_none()
                && (self.producer(fragment).is_none() || built_after_entry)
        })
    }

    /// Plan every segment of one logical index together: siblings decide
    /// coverage jointly, and a fragment a member covers directly is never
    /// derived for another. A segment is excluded only when it is not caught
    /// up and this build cannot translate it, when it has no stored bitmap, or
    /// when the history is uninterpretable; a translated segment with no coverage left stays in
    /// the group.
    pub fn plan(&self, context: &ReadContext<'_>, group: &[SegmentSummary<'_>]) -> Vec<ReadPlan> {
        let caught_up: Vec<bool> = group
            .iter()
            .map(|segment| self.is_caught_up(context, segment))
            .collect();
        let mut members = Vec::with_capacity(group.len());
        let mut provenance = Vec::with_capacity(group.len());
        for (position, segment) in group.iter().enumerate() {
            let Some(bitmap) = segment.fragment_bitmap else {
                continue;
            };
            let admitted = caught_up[position]
                || (!self.has_unsupported_transitions() && segment.translatable);
            if admitted {
                members.push(position);
                provenance.push(bitmap.clone());
            }
        }
        let mut plans = vec![ReadPlan::Excluded; group.len()];
        for (position, plan) in members
            .into_iter()
            .zip(self.translation_plans(context, &provenance))
        {
            plans[position] = if caught_up[position] {
                ReadPlan::Direct {
                    coverage: plan.coverage,
                }
            } else {
                ReadPlan::Translate(plan)
            };
        }
        plans
    }

    /// The live fragments each segment of `group` answers for, in order:
    /// [`Self::plan`]'s coverage, empty for an excluded segment.
    pub fn effective_coverage(
        &self,
        context: &ReadContext<'_>,
        group: &[SegmentSummary<'_>],
    ) -> Vec<RoaringBitmap> {
        self.plan(context, group)
            .into_iter()
            .map(|plan| match plan {
                ReadPlan::Direct { coverage } => coverage,
                ReadPlan::Translate(plan) => plan.coverage,
                ReadPlan::Excluded => RoaringBitmap::new(),
            })
            .collect()
    }

    /// The fragments of `stored` a reader can still relate to the live
    /// fragments: those that are live or take part in a retained transition.
    /// Any other was deleted outright off the history, and no reader translates
    /// it. While the history carries transitions this build cannot interpret,
    /// a fragment the retained ledger does not name may belong to a dropped
    /// one, so all of `stored` is returned.
    pub fn traceable_fragments(
        &self,
        context: &ReadContext<'_>,
        stored: &RoaringBitmap,
    ) -> RoaringBitmap {
        if self.has_unsupported_transitions() {
            return stored.clone();
        }
        stored
            .iter()
            .filter(|&fragment| {
                context.live_fragments.contains(fragment) || self.contains_fragment(fragment)
            })
            .collect()
    }

    /// Resolve the coverage, sibling exclusions and path of each segment whose
    /// stored bitmap is in `provenance`, in one pass, so "direct coverage
    /// wins" is owned by one algorithm.
    ///
    /// Coverage: each live fragment backtracks to the nearest available index
    /// coverage. A mapping requires complete source coverage; failure for one
    /// destination does not discard another destination's coverage. Every
    /// contributing segment is retained.
    ///
    /// Exclusions: the fragments directly covered by other group members,
    /// derived from the same `direct` map the backtrack builds. This is
    /// deliberately an over-approximation of each segment's true sibling
    /// contention: fragments that are not on a path this segment translates are
    /// never checked per-hop, so extra members are inert. Do not "optimize"
    /// this to exact per-path sets.
    pub fn translation_plans(
        &self,
        context: &ReadContext<'_>,
        provenance: &[RoaringBitmap],
    ) -> Vec<TranslationPlan> {
        let mut direct: HashMap<u32, Vec<usize>> = HashMap::new();
        for (segment, bitmap) in provenance.iter().enumerate() {
            for fragment in bitmap {
                direct.entry(fragment).or_default().push(segment);
            }
        }
        // Direct coverage takes precedence: a fragment resolves to its direct
        // segments when present and to its producing transition otherwise. The
        // transition resolution is shared by all of that transition's
        // destinations; None records incomplete source coverage.
        let mut transitions: HashMap<usize, Option<Vec<usize>>> = HashMap::new();
        let mut coverage = vec![RoaringBitmap::new(); provenance.len()];
        let mut pending = Vec::new();
        for destination in context.live_fragments.iter() {
            let producer = match (direct.get(&destination), self.producer(destination)) {
                (Some(segments), _) => {
                    for &segment in segments {
                        coverage[segment].insert(destination);
                    }
                    continue;
                }
                (None, Some(producer)) => producer,
                (None, None) => continue,
            };
            pending.push((producer, false));
            while let Some((index, expanded)) = pending.pop() {
                if transitions.contains_key(&index) {
                    continue;
                }
                let sources = self.transitions()[index].sources();
                if !expanded {
                    pending.push((index, true));
                    pending.extend(sources.iter().filter_map(|source| {
                        let source = source.id as u32;
                        (!direct.contains_key(&source))
                            .then(|| self.producer(source))
                            .flatten()
                            .map(|producer| (producer, false))
                    }));
                    continue;
                }
                let mut segments = Vec::new();
                let complete = sources.iter().all(|source| {
                    let source = source.id as u32;
                    let contributors = direct.get(&source).or_else(|| {
                        self.producer(source)
                            .and_then(|producer| transitions.get(&producer))
                            .and_then(|resolution| resolution.as_ref())
                    });
                    match contributors {
                        Some(contributors) => {
                            segments.extend_from_slice(contributors);
                            true
                        }
                        None => false,
                    }
                });
                let resolution = complete.then(|| {
                    segments.sort_unstable();
                    segments.dedup();
                    segments
                });
                transitions.insert(index, resolution);
            }
            if let Some(Some(segments)) = transitions.get(&producer) {
                for &segment in segments {
                    coverage[segment].insert(destination);
                }
            }
        }
        let group_direct: RoaringBitmap = direct.keys().copied().collect();
        // Invert the resolutions: a transition whose contributors include a
        // segment is on that segment's translation path.
        let mut paths = vec![Vec::new(); provenance.len()];
        for (&index, resolution) in &transitions {
            for &segment in resolution.iter().flatten() {
                paths[segment].push(index);
            }
        }
        provenance
            .iter()
            .zip(coverage)
            .zip(paths)
            .map(|((own, coverage), mut path)| {
                path.sort_unstable();
                TranslationPlan {
                    coverage,
                    excluded: &group_direct - own,
                    path,
                }
            })
            .collect()
    }

    /// The ownership of a committed segment whose manifest bitmap is `stored`.
    pub fn segment_ownership(&self, stored: &RoaringBitmap) -> SegmentOwnership {
        SegmentOwnership {
            stored: stored.clone(),
            descendants: self.reachable(stored, true),
        }
    }

    /// Every fragment reached from `fragments` through retained transitions,
    /// following them to their destinations (`forward`) or to their sources.
    /// Each transition is expanded once, so the walk is linear in the ledger.
    fn reachable(&self, fragments: &RoaringBitmap, forward: bool) -> RoaringBitmap {
        self.reachable_with_visits(fragments, forward).0
    }

    /// [`Self::reachable`] and the number of endpoint digests it visited.
    fn reachable_with_visits(
        &self,
        fragments: &RoaringBitmap,
        forward: bool,
    ) -> (RoaringBitmap, usize) {
        let transitions = self.transitions();
        // Every endpoint on one side of a transition leads to the same
        // transition, so it is expanded only the first time it is reached.
        let mut expanded = vec![false; transitions.len()];
        let mut reached = RoaringBitmap::new();
        let mut visits = 0;
        let mut pending: Vec<u32> = fragments.iter().collect();
        while let Some(fragment) = pending.pop() {
            let index = if forward {
                self.consumer(fragment)
            } else {
                self.producer(fragment)
            };
            let Some(index) = index else {
                continue;
            };
            if std::mem::replace(&mut expanded[index], true) {
                continue;
            }
            let next = if forward {
                transitions[index].destinations()
            } else {
                transitions[index].sources()
            };
            for digest in next {
                visits += 1;
                let id = digest.id as u32;
                if reached.insert(id) {
                    pending.push(id);
                }
            }
        }
        (reached, visits)
    }

    /// The translation identity of one segment: a hash of everything that
    /// decides its translated output, so cached objects that embed translated
    /// addresses can be keyed by it and go cold only when that state changes.
    ///
    /// [`Self::translate`] is a function of the mappings on the segment's
    /// path, the liveness of the fragments along it, `excluded`, `coverage`
    /// and `ownership`. The hash therefore covers `coverage` (live fragments
    /// only, so a fragment dropped from the manifest changes it), `excluded`
    /// restricted to the destinations of the path (sibling churn elsewhere in
    /// the group cannot change this segment's output), the fingerprints of
    /// the path transitions in ledger order (a trimmed or replaced transition
    /// on the path changes it; one elsewhere does not) and whether the ledger
    /// dropped unsupported transitions. The FRI entry's UUID is deliberately
    /// not part of it: every rewrite and trim mints a new one, even for
    /// transitions this segment never touches.
    ///
    /// With `ownership`, it is hashed with its descendants, and `excluded` is
    /// also hashed on `coverage` and its ancestors: an owned row starting in
    /// `excluded` is dropped, which changes the output only for a start from
    /// which `coverage` is reachable. Without ownership the identity is
    /// unchanged from before ownership existed.
    pub fn translation_fingerprint(
        &self,
        coverage: &RoaringBitmap,
        excluded: &RoaringBitmap,
        ownership: Option<&SegmentOwnership>,
        path: &[usize],
    ) -> [u8; 32] {
        let transitions = self.transitions();
        let mut relevant: RoaringBitmap = path
            .iter()
            .flat_map(|&index| transitions[index].destinations())
            .map(|destination| destination.id as u32)
            .collect();
        let tag: &[u8] = if ownership.is_some() {
            relevant |= coverage | &self.reachable(coverage, false);
            b"fri-translation/2"
        } else {
            b"fri-translation/1"
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(tag);
        hasher.update(&[u8::from(self.has_unsupported_transitions())]);
        hasher.update(b"coverage");
        // The serialized form is canonical for a given set; the hasher
        // implements `io::Write`, so nothing is buffered.
        coverage
            .serialize_into(&mut hasher)
            .expect("hashing a bitmap cannot fail");
        hasher.update(b"excluded");
        (excluded & relevant)
            .serialize_into(&mut hasher)
            .expect("hashing a bitmap cannot fail");
        if let Some(ownership) = ownership {
            hasher.update(b"ownership");
            for bitmap in [&ownership.stored, &ownership.descendants] {
                bitmap
                    .serialize_into(&mut hasher)
                    .expect("hashing a bitmap cannot fail");
            }
        }
        hasher.update(b"path");
        for &index in path {
            hasher.update(transitions[index].fingerprint());
        }
        *hasher.finalize().as_bytes()
    }

    /// Translate physical row IDs through supported lineage, stopping at live
    /// fragments. Missing or deleted paths produce `None`; input order and
    /// duplicates are preserved. `remap(index, rows)` translates `rows`
    /// through the transition at `index`, returning one result per input.
    ///
    /// Paths that enter `excluded_fragments` are dropped. They are checked
    /// after each mapping, not only at live destinations: branches may
    /// reconverge.
    ///
    /// Without `ownership` starting addresses are not excluded, because legacy
    /// metadata can already describe projected coverage rather than the
    /// original addresses stored in an index. With it, a row is kept only if
    /// its start lies in the stored bitmap or its descendants, or some hop
    /// output lies in the stored bitmap (projected legacy metadata). A row
    /// whose start is in the stored bitmap or its descendants and in
    /// `excluded_fragments` is dropped (a sibling's direct coverage wins at
    /// the start as on every hop); any other start may still reach a
    /// projected stored bitmap, which the per-hop exclusion guards.
    pub async fn translate<F, Fut>(
        &self,
        context: &ReadContext<'_>,
        row_ids: &[u64],
        excluded_fragments: &RoaringBitmap,
        ownership: Option<&SegmentOwnership>,
        remap: F,
    ) -> Result<Vec<Option<u64>>>
    where
        F: Fn(usize, Vec<u64>) -> Fut,
        Fut: Future<Output = Result<Vec<Option<u64>>>>,
    {
        let fragment = |row_id: u64| RowAddress::from(row_id).fragment_id();
        let mut result = Vec::with_capacity(row_ids.len());
        for batch in row_ids.chunks(64 * 1024) {
            let mut output: Vec<_> = batch.iter().copied().map(Some).collect();
            let mut owned: Vec<bool> = batch
                .iter()
                .map(|&row_id| {
                    ownership.is_none_or(|ownership| {
                        ownership.stored.contains(fragment(row_id))
                            || ownership.descendants.contains(fragment(row_id))
                    })
                })
                .collect();
            let mut pending: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (position, address) in output.iter_mut().enumerate() {
                let current = fragment(batch[position]);
                if ownership.is_some() && owned[position] && excluded_fragments.contains(current) {
                    *address = None;
                    continue;
                }
                if context.live_fragments.contains(current) {
                    continue;
                }
                if let Some(consumer) = self.consumer(current) {
                    pending.entry(consumer).or_default().push(position);
                } else {
                    *address = None;
                }
            }
            while let Some((index, positions)) = pending.pop_first() {
                let rows: Vec<_> = positions
                    .iter()
                    .map(|&position| {
                        output[position].ok_or_else(|| {
                            Error::internal("deleted address queued for FRI translation")
                        })
                    })
                    .collect::<Result<_>>()?;
                let rows = remap(index, rows).await?;
                if rows.len() != positions.len() {
                    return Err(Error::internal(
                        "mapping reader changed translation batch length",
                    ));
                }
                for (position, address) in positions.into_iter().zip(rows) {
                    let address =
                        address.filter(|&row_id| !excluded_fragments.contains(fragment(row_id)));
                    output[position] = address;
                    if let Some(current) = address {
                        owned[position] |= ownership
                            .is_some_and(|ownership| ownership.stored.contains(fragment(current)));
                        let current = fragment(current);
                        if context.live_fragments.contains(current) {
                            continue;
                        }
                        if let Some(consumer) = self.consumer(current) {
                            pending.entry(consumer).or_default().push(position);
                        } else {
                            output[position] = None;
                        }
                    }
                }
            }
            for (address, owned) in output.iter_mut().zip(owned) {
                if !owned {
                    *address = None;
                }
            }
            result.extend(output);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use lance_core::utils::fragment_reuse::{MappingReader, OrderedCompactionMapping};
    use prost::Message;
    use prost::encoding::WireType;
    use roaring::RoaringTreemap;
    use rstest::rstest;

    use super::*;
    use crate::format::pb::fragment_reuse_index_details::{
        self as pb, FragmentDigest, InlineContent, Transition, transition,
    };
    use crate::system_index::frag_reuse::ledger::Mapping;

    const ENTRY_VERSION: u64 = 10;

    fn field(tag: u32, bytes: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        prost::encoding::encode_key(tag, WireType::LengthDelimited, &mut output);
        prost::encoding::encode_varint(bytes.len() as u64, &mut output);
        output.extend_from_slice(bytes);
        output
    }

    fn addr(fragment: u32, offset: u32) -> u64 {
        u64::from(RowAddress::new_from_parts(fragment, offset))
    }

    fn changed_row_addrs(kept: impl IntoIterator<Item = u64>) -> Vec<u8> {
        let mut bytes = Vec::new();
        RoaringTreemap::from_iter(kept)
            .serialize_into(&mut bytes)
            .unwrap();
        bytes
    }

    fn ordered_compaction(kept: impl IntoIterator<Item = u64>) -> Option<transition::Mapping> {
        Some(transition::Mapping::OrderedCompaction(
            pb::OrderedCompaction {
                changed_row_addrs: changed_row_addrs(kept),
            },
        ))
    }

    fn bitmaps(values: &[&[u32]]) -> Vec<RoaringBitmap> {
        values
            .iter()
            .map(|value| value.iter().copied().collect())
            .collect()
    }

    /// A decoded history over `live` fragments, with a reader for each
    /// supported transition.
    struct Reader {
        ledger: FragReuseLedger,
        live: RoaringBitmap,
        mappings: Vec<OrderedCompactionMapping>,
    }

    impl Reader {
        fn new(content: Vec<u8>, live: &[u32]) -> Self {
            let ledger = FragReuseLedger::decode_content(1, content.into()).unwrap();
            let mappings = ledger
                .transitions()
                .iter()
                .map(|transition| {
                    let Mapping::OrderedCompaction(remap) = transition.mapping() else {
                        unreachable!()
                    };
                    OrderedCompactionMapping::new(remap.clone())
                })
                .collect();
            Self {
                ledger,
                live: live.iter().copied().collect(),
                mappings,
            }
        }

        fn context(&self) -> ReadContext<'_> {
            ReadContext {
                entry_version: ENTRY_VERSION,
                live_fragments: &self.live,
            }
        }

        fn translation_plans(&self, provenance: &[RoaringBitmap]) -> Vec<TranslationPlan> {
            self.ledger.translation_plans(&self.context(), provenance)
        }

        fn coverage(&self, provenance: &[RoaringBitmap]) -> Vec<RoaringBitmap> {
            self.translation_plans(provenance)
                .into_iter()
                .map(|plan| plan.coverage)
                .collect()
        }

        fn traceable_fragments(&self, stored: &[u32]) -> RoaringBitmap {
            self.ledger
                .traceable_fragments(&self.context(), &stored.iter().copied().collect())
        }

        async fn translate(
            &self,
            row_ids: &[u64],
            excluded: &RoaringBitmap,
            ownership: Option<&SegmentOwnership>,
        ) -> Vec<Option<u64>> {
            self.ledger
                .translate(
                    &self.context(),
                    row_ids,
                    excluded,
                    ownership,
                    |index, rows| {
                        let mapping = &self.mappings[index];
                        async move { mapping.remap_row_ids(&rows).await }
                    },
                )
                .await
                .unwrap()
        }

        /// Translate `inputs` as committed segment `segment` of the group
        /// `provenance`, before the final coverage filter.
        async fn translate_as(
            &self,
            provenance: &[RoaringBitmap],
            segment: usize,
            inputs: &[u64],
        ) -> Vec<Option<u64>> {
            let plan = &self.translation_plans(provenance)[segment];
            let ownership = self.ledger.segment_ownership(&provenance[segment]);
            self.translate(inputs, &plan.excluded, Some(&ownership))
                .await
        }

        /// `translate_as` without ownership: the admission before it existed.
        async fn translate_unowned(
            &self,
            provenance: &[RoaringBitmap],
            segment: usize,
            inputs: &[u64],
        ) -> Vec<Option<u64>> {
            let plan = &self.translation_plans(provenance)[segment];
            self.translate(inputs, &plan.excluded, None).await
        }
    }

    fn unit_digest(id: u32) -> FragmentDigest {
        FragmentDigest {
            id: u64::from(id),
            physical_rows: 1,
            num_deleted_rows: 0,
        }
    }

    /// One single-row-per-fragment compaction from `sources` to `destinations`.
    fn unit_compaction(sources: &[u32], destinations: &[u32]) -> Transition {
        Transition {
            sources: sources.iter().copied().map(unit_digest).collect(),
            destinations: destinations.iter().copied().map(unit_digest).collect(),
            mapping: ordered_compaction(sources.iter().map(|&source| addr(source, 0))),
        }
    }

    // A,B -> C,D -> E,F. Each destination contains one row. Coverage is
    // conservative for each mapping and requires both source fragments.
    fn chain_reader(live: &[u32]) -> Reader {
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![
                unit_compaction(&[0, 1], &[2, 3]),
                unit_compaction(&[2, 3], &[4, 5]),
            ],
        };
        Reader::new(content.encode_to_vec(), live)
    }

    /// [`chain_reader`]'s history with {0, 1} -> {2, 3} recorded as a legacy
    /// version at `legacy_version` and lifted, then the tagged {2, 3} -> {4, 5}.
    fn lifted_chain_reader(legacy_version: u64, live: &[u32]) -> Reader {
        let content = InlineContent {
            legacy_versions: vec![pb::Version {
                dataset_version: legacy_version,
                groups: vec![pb::Group {
                    changed_row_addrs: changed_row_addrs([addr(0, 0), addr(1, 0)]),
                    old_fragments: vec![unit_digest(0), unit_digest(1)],
                    new_fragments: vec![unit_digest(2), unit_digest(3)],
                }],
            }],
            transitions: vec![unit_compaction(&[2, 3], &[4, 5])],
        };
        Reader::new(content.encode_to_vec(), live)
    }

    fn summary(
        bitmap: Option<&RoaringBitmap>,
        dataset_version: u64,
        translatable: bool,
    ) -> SegmentSummary<'_> {
        SegmentSummary {
            fragment_bitmap: bitmap,
            dataset_version,
            translatable,
        }
    }

    #[rstest]
    #[case::built_after_the_entry(&[4], ENTRY_VERSION + 1, true)]
    // Bitmaps written by earlier versions may name destinations while the
    // stored addresses are still the sources'.
    #[case::names_a_destination_at_the_entry(&[4], ENTRY_VERSION, false)]
    #[case::off_the_history(&[9], 1, true)]
    #[case::names_a_retired_fragment(&[0, 4], ENTRY_VERSION + 1, false)]
    #[case::empty(&[], 1, true)]
    fn tagged_segments_are_caught_up_after_the_entry(
        #[case] bitmap: &[u32],
        #[case] dataset_version: u64,
        #[case] expected: bool,
    ) {
        let reader = chain_reader(&[4, 5, 9]);
        let bitmap: RoaringBitmap = bitmap.iter().copied().collect();
        let segment = summary(Some(&bitmap), dataset_version, true);
        assert_eq!(
            reader.ledger.is_caught_up(&reader.context(), &segment),
            expected
        );
    }

    /// Released writers could stamp a legacy record before an index that still
    /// holds its sources' addresses, so a lifted transition is bounded by the
    /// entry version, never its own stamp.
    #[rstest]
    #[case::after_the_legacy_version_only(4, false)]
    #[case::at_the_entry_version(ENTRY_VERSION, false)]
    #[case::after_the_entry_version(ENTRY_VERSION + 1, true)]
    fn lifted_transitions_are_bounded_by_the_entry_version(
        #[case] dataset_version: u64,
        #[case] expected: bool,
    ) {
        // Only the lifted {0, 1} -> {2, 3}, stamped 3, is retained.
        let content = InlineContent {
            legacy_versions: vec![pb::Version {
                dataset_version: 3,
                groups: vec![pb::Group {
                    changed_row_addrs: changed_row_addrs([addr(0, 0), addr(1, 0)]),
                    old_fragments: vec![unit_digest(0), unit_digest(1)],
                    new_fragments: vec![unit_digest(2), unit_digest(3)],
                }],
            }],
            transitions: vec![],
        };
        let reader = Reader::new(content.encode_to_vec(), &[2, 3]);
        let bitmap = RoaringBitmap::from_iter([2]);
        let segment = summary(Some(&bitmap), dataset_version, false);
        assert_eq!(
            reader.ledger.is_caught_up(&reader.context(), &segment),
            expected
        );
    }

    #[test]
    fn a_lifted_and_tagged_chain_needs_both_versions() {
        let reader = lifted_chain_reader(3, &[4, 5]);
        let bitmap = RoaringBitmap::from_iter([4]);
        for (dataset_version, expected) in [(4, false), (ENTRY_VERSION + 1, true)] {
            let segment = summary(Some(&bitmap), dataset_version, true);
            assert_eq!(
                reader.ledger.is_caught_up(&reader.context(), &segment),
                expected,
                "version {dataset_version}"
            );
        }
    }

    /// #10693: a segment of a kind that cannot translate, rebuilt over the
    /// destinations of a tagged transition, is read directly instead of
    /// falling back to a scan.
    #[rstest]
    #[case::rebuilt(ENTRY_VERSION + 1, false, "direct")]
    #[case::stale_untranslatable(ENTRY_VERSION, false, "excluded")]
    #[case::stale_translatable(ENTRY_VERSION, true, "translate")]
    fn plan_reads_a_caught_up_segment_directly(
        #[case] dataset_version: u64,
        #[case] translatable: bool,
        #[case] expected: &str,
    ) {
        let reader = chain_reader(&[4, 5]);
        let bitmap = RoaringBitmap::from_iter([4, 5]);
        let plans = reader.ledger.plan(
            &reader.context(),
            &[summary(Some(&bitmap), dataset_version, translatable)],
        );
        let kind = match &plans[0] {
            ReadPlan::Direct { coverage } => {
                assert_eq!(coverage, &bitmap);
                "direct"
            }
            ReadPlan::Translate(plan) => {
                assert_eq!(plan.coverage, bitmap);
                "translate"
            }
            ReadPlan::Excluded => "excluded",
        };
        assert_eq!(kind, expected);
    }

    /// A rebuilt segment over a fragment later deleted outright is still read
    /// directly, for the fragments that remain live.
    #[test]
    fn a_caught_up_segment_stays_direct_after_a_delete() {
        const DELETED: u32 = 9;
        let reader = chain_reader(&[4, 5]);
        let bitmap = RoaringBitmap::from_iter([4, 5, DELETED]);
        let plans = reader.ledger.plan(
            &reader.context(),
            &[summary(Some(&bitmap), ENTRY_VERSION + 1, false)],
        );
        assert_eq!(
            plans,
            vec![ReadPlan::Direct {
                coverage: RoaringBitmap::from_iter([4, 5])
            }]
        );
    }

    #[test]
    fn plan_decides_siblings_together() {
        let reader = chain_reader(&[4, 5]);
        let [own_zero, own_one, own_four] = [[0], [1], [4]].map(RoaringBitmap::from_iter);
        let group = [
            summary(Some(&own_zero), 1, true),
            summary(Some(&own_one), 1, true),
            summary(Some(&own_four), ENTRY_VERSION + 1, false),
        ];
        let plans = reader.ledger.plan(&reader.context(), &group);
        // F4 is covered directly by the rebuilt segment, so the translated
        // pair derives only F5 and must drop paths entering F4.
        let ReadPlan::Translate(zero) = &plans[0] else {
            panic!("{plans:?}")
        };
        assert_eq!(zero.coverage, RoaringBitmap::from_iter([5]));
        assert_eq!(zero.excluded, RoaringBitmap::from_iter([1, 4]));
        assert_eq!(
            plans[2],
            ReadPlan::Direct {
                coverage: own_four.clone()
            }
        );
        assert_eq!(
            reader.ledger.effective_coverage(&reader.context(), &group),
            bitmaps(&[&[5], &[5], &[4]])
        );

        // An excluded sibling covers nothing, so it cannot claim F4.
        let stale = [group[0], group[1], summary(Some(&own_four), 1, false)];
        assert_eq!(
            reader.ledger.effective_coverage(&reader.context(), &stale),
            bitmaps(&[&[4, 5], &[4, 5], &[]])
        );
    }

    /// #10623: losing every live fragment is not a reason to leave the group;
    /// FTS still needs the segment's tokenizer settings.
    #[test]
    fn a_translated_segment_without_coverage_stays_in_its_group() {
        let reader = chain_reader(&[4, 5]);
        let own_zero = RoaringBitmap::from_iter([0]);
        let plans = reader
            .ledger
            .plan(&reader.context(), &[summary(Some(&own_zero), 1, true)]);
        assert_eq!(plans, vec![ReadPlan::Translate(TranslationPlan::default())]);
    }

    #[test]
    fn plan_excludes_what_it_cannot_read() {
        let reader = chain_reader(&[4, 5]);
        let plans = reader
            .ledger
            .plan(&reader.context(), &[summary(None, ENTRY_VERSION + 1, true)]);
        assert_eq!(plans, vec![ReadPlan::Excluded]);

        let reader = mixed_chain_reader(true);
        let bitmap = RoaringBitmap::from_iter([3]);
        let plans = reader.ledger.plan(
            &reader.context(),
            &[summary(Some(&bitmap), ENTRY_VERSION + 1, true)],
        );
        assert_eq!(
            plans,
            vec![ReadPlan::Excluded],
            "an uninterpretable history excludes every segment"
        );
    }

    #[rstest]
    #[case::nearest_coverage(vec![vec![0], vec![1], vec![2, 3]], vec![vec![], vec![], vec![4, 5]])]
    #[case::mixed_depths(vec![vec![0], vec![1], vec![2]], vec![vec![4, 5], vec![4, 5], vec![4, 5]])]
    #[case::independent_destination(vec![vec![0], vec![4]], vec![vec![], vec![4]])]
    #[case::direct_and_derived(vec![vec![0], vec![1], vec![4]], vec![vec![5], vec![5], vec![4]])]
    fn coverage_resolves_each_destination_independently(
        #[case] provenance: Vec<Vec<u32>>,
        #[case] expected: Vec<Vec<u32>>,
    ) {
        let reader = chain_reader(&[4, 5]);
        let bitmaps = |values: Vec<Vec<u32>>| {
            values
                .into_iter()
                .map(RoaringBitmap::from_iter)
                .collect::<Vec<_>>()
        };
        assert_eq!(reader.coverage(&bitmaps(provenance)), bitmaps(expected));
    }

    /// Live {4, 5}; the history names 0 to 5. Fragment 9 is neither: it was
    /// deleted outright and is left out.
    #[test]
    fn an_off_history_deleted_fragment_is_not_traceable() {
        let reader = chain_reader(&[4, 5]);
        assert_eq!(
            reader.traceable_fragments(&[0, 4, 9]),
            RoaringBitmap::from_iter([0, 4])
        );
        assert!(reader.traceable_fragments(&[9]).is_empty());
    }

    /// The retired sources of a lifted record are traceable like any other;
    /// fragment 9 is not.
    #[test]
    fn a_retired_source_of_a_lifted_record_is_traceable() {
        let reader = lifted_chain_reader(1, &[4, 5]);
        assert!(!reader.ledger.has_unsupported_transitions());
        assert_eq!(
            reader.traceable_fragments(&[0, 1, 4, 9]),
            RoaringBitmap::from_iter([0, 1, 4])
        );
    }

    #[test]
    fn translation_plans_excludes_the_sibling_direct_union() {
        let reader = chain_reader(&[4, 5]);
        // Segments X, Y, Z with mixed direct and derived coverage.
        let provenance = bitmaps(&[&[0], &[1], &[4]]);
        let plans = reader.translation_plans(&provenance);
        // Exclusions equal the old sibling-union formula: everything any group
        // member covers directly, minus the segment's own provenance.
        let group: RoaringBitmap = provenance.iter().flatten().collect();
        for (plan, own) in plans.iter().zip(&provenance) {
            assert_eq!(plan.excluded, &group - own);
        }
        assert_eq!(plans[0].excluded, RoaringBitmap::from_iter([1, 4]));
        assert_eq!(plans[1].excluded, RoaringBitmap::from_iter([0, 4]));
        assert_eq!(plans[2].excluded, RoaringBitmap::from_iter([0, 1]));
        // X and Y reach F5 through both transitions; Z covers F4 directly and
        // passes through none.
        assert_eq!(plans[0].path, vec![0, 1]);
        assert_eq!(plans[1].path, vec![0, 1]);
        assert!(plans[2].path.is_empty());

        // The translation identity follows exactly the inputs of the
        // translated output: coverage, the exclusions on the path's
        // destinations, and the path itself.
        let fingerprint = |coverage: &RoaringBitmap, excluded: &RoaringBitmap, path: &[usize]| {
            reader
                .ledger
                .translation_fingerprint(coverage, excluded, None, path)
        };
        let x = &plans[0];
        let base = fingerprint(&x.coverage, &x.excluded, &x.path);
        assert_eq!(
            base,
            fingerprint(&x.coverage, &x.excluded, &x.path),
            "deterministic"
        );
        // X and Y share coverage, path and on-path exclusions ({4}), so they
        // share an identity; their own content is told apart by the index
        // UUID namespace layered on top.
        let y = &plans[1];
        assert_eq!(base, fingerprint(&y.coverage, &y.excluded, &y.path));
        let z = &plans[2];
        assert_ne!(
            base,
            fingerprint(&z.coverage, &z.excluded, &z.path),
            "a direct segment differs"
        );
        assert_ne!(
            base,
            fingerprint(&RoaringBitmap::new(), &x.excluded, &x.path),
            "coverage is part of the identity"
        );
        assert_ne!(
            base,
            fingerprint(&x.coverage, &x.excluded, &x.path[..1]),
            "a transition dropped from the path changes the identity"
        );
        // Exclusions outside the path's destinations {2, 3, 4, 5} are inert:
        // sibling churn elsewhere in the group cannot change X's output.
        let mut off_path = x.excluded.clone();
        off_path.insert(99);
        assert_eq!(
            base,
            fingerprint(&x.coverage, &off_path, &x.path),
            "an exclusion off the path leaves the identity unchanged"
        );
        let mut on_path = x.excluded.clone();
        on_path.insert(5);
        assert_ne!(
            base,
            fingerprint(&x.coverage, &on_path, &x.path),
            "an exclusion on a path destination changes the identity"
        );
    }

    /// 2 -> 3, 0 -> 1, 1 -> 2 in that wire order, two rows each; live {3, 9}.
    /// With `unknown_middle`, 1 -> 2 carries a mapping this build cannot read.
    fn mixed_chain_reader(unknown_middle: bool) -> Reader {
        let digest = |id| FragmentDigest {
            id,
            physical_rows: 2,
            num_deleted_rows: 0,
        };
        let ordered = |source: u32, destination| Transition {
            sources: vec![digest(u64::from(source))],
            destinations: vec![digest(destination)],
            mapping: ordered_compaction([addr(source, 0), addr(source, 1)]),
        };
        let mut content = Vec::new();
        for mut transition in [ordered(2, 3), ordered(0, 1), ordered(1, 2)] {
            let is_unknown = unknown_middle && transition.sources[0].id == 1;
            if is_unknown {
                transition.mapping = None;
            }
            let mut raw = transition.encode_to_vec();
            if is_unknown {
                raw.extend(field(17, b"future mapping"));
            }
            content.extend(field(2, &raw));
        }
        Reader::new(content, &[3, 9])
    }

    #[rstest]
    #[case::complete(false)]
    #[case::unknown_middle_mapping(true)]
    #[tokio::test]
    async fn mixed_chain_keeps_independent_direct_coverage(#[case] unknown_middle: bool) {
        let reader = mixed_chain_reader(unknown_middle);
        let inputs = [0, 1, 2, 3, 9].map(|f| addr(f, 1));
        assert_eq!(
            reader
                .translate(&inputs, &RoaringBitmap::from_iter([2]), None)
                .await,
            vec![
                None,
                None,
                Some(addr(3, 1)),
                Some(inputs[3]),
                Some(inputs[4])
            ],
        );
        assert_eq!(
            reader.translate(&inputs, &RoaringBitmap::new(), None).await,
            vec![
                (!unknown_middle).then_some(addr(3, 1)),
                (!unknown_middle).then_some(addr(3, 1)),
                Some(addr(3, 1)),
                Some(inputs[3]),
                Some(inputs[4])
            ]
        );
        assert_eq!(
            reader
                .coverage(&bitmaps(&[&[0], &[2]]))
                .into_iter()
                .map(|coverage| coverage & &reader.live)
                .collect::<Vec<_>>(),
            bitmaps(&[&[], &[3]])
        );
    }

    #[test]
    fn ownership_is_part_of_the_translation_identity() {
        let reader = chain_reader(&[4, 5]);
        let provenance = bitmaps(&[&[0], &[1], &[4]]);
        let plans = reader.translation_plans(&provenance);
        let ownership: Vec<_> = provenance
            .iter()
            .map(|stored| reader.ledger.segment_ownership(stored))
            .collect();
        // F0 and F1 are rewritten into F2 and F3, then into F4 and F5; F4 is
        // never rewritten.
        for ownership in &ownership[..2] {
            assert_eq!(
                ownership.descendants,
                RoaringBitmap::from_iter([2, 3, 4, 5])
            );
        }
        assert!(ownership[2].descendants.is_empty());

        let fingerprint = |plan: &TranslationPlan,
                           excluded: &RoaringBitmap,
                           ownership: Option<&SegmentOwnership>| {
            reader
                .ledger
                .translation_fingerprint(&plan.coverage, excluded, ownership, &plan.path)
        };
        let x = &plans[0];
        let base = fingerprint(x, &x.excluded, Some(&ownership[0]));
        assert_eq!(base, fingerprint(x, &x.excluded, Some(&ownership[0])));
        assert_ne!(
            base,
            fingerprint(x, &x.excluded, None),
            "admitting every resolved row differs from owning"
        );
        assert_ne!(
            base,
            fingerprint(x, &x.excluded, Some(&ownership[1])),
            "a different stored bitmap changes the identity"
        );
        assert_ne!(
            base,
            fingerprint(
                x,
                &x.excluded,
                Some(
                    &reader
                        .ledger
                        .segment_ownership(&RoaringBitmap::from_iter([0, 99]))
                )
            ),
            "a wider stored bitmap changes the identity"
        );
        // F1 is an ancestor of X's coverage: excluding it at the start
        // matters only under ownership.
        let mut on_source = x.excluded.clone();
        on_source.remove(1);
        assert_ne!(base, fingerprint(x, &on_source, Some(&ownership[0])));
        assert_eq!(
            fingerprint(x, &x.excluded, None),
            fingerprint(x, &on_source, None)
        );
        let mut off_path = x.excluded.clone();
        off_path.insert(99);
        assert_eq!(
            base,
            fingerprint(x, &off_path, Some(&ownership[0])),
            "an exclusion that cannot reach the coverage leaves the identity unchanged"
        );
    }

    /// `(sources, destinations, kept)` of one ordered-compaction transition.
    type CompactionStep<'a> = (&'a [(u32, u64)], &'a [(u32, u64)], &'a [(u32, u32)]);

    /// An inline ordered-compaction history. Each transition is `(sources,
    /// destinations, kept)`: fragments as `(id, physical_rows)` and the
    /// surviving source rows as `(fragment, offset)`; a source row not kept
    /// was deleted.
    fn ordered_reader(transitions: &[CompactionStep<'_>], live: &[u32]) -> Reader {
        let transitions = transitions
            .iter()
            .map(|&(sources, destinations, kept)| {
                let source = |&(id, physical_rows): &(u32, u64)| FragmentDigest {
                    id: u64::from(id),
                    physical_rows,
                    num_deleted_rows: physical_rows
                        - kept.iter().filter(|(fragment, _)| *fragment == id).count() as u64,
                };
                let destination = |&(id, physical_rows): &(u32, u64)| FragmentDigest {
                    id: u64::from(id),
                    physical_rows,
                    num_deleted_rows: 0,
                };
                Transition {
                    sources: sources.iter().map(source).collect(),
                    destinations: destinations.iter().map(destination).collect(),
                    mapping: ordered_compaction(
                        kept.iter()
                            .map(|&(fragment, offset)| addr(fragment, offset)),
                    ),
                }
            })
            .collect();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions,
        };
        Reader::new(content.encode_to_vec(), live)
    }

    // {0,1} -> 25 and {10,11} -> 24; F0 holds two rows, the second deleted.
    fn merge_reader() -> Reader {
        ordered_reader(
            &[
                (&[(0, 2), (1, 1)], &[(25, 2)], &[(0, 0), (1, 0)]),
                (&[(10, 1), (11, 1)], &[(24, 2)], &[(10, 0), (11, 0)]),
            ],
            &[24, 25],
        )
    }

    #[tokio::test]
    async fn a_withdrawn_start_joined_with_an_owned_fragment_is_dropped() {
        // A was built over {10, 11} and narrowed to {11} when F10 was
        // rewritten in place and re-indexed by B; {10, 11} -> 20 then joins
        // them.
        let reader = ordered_reader(
            &[(&[(10, 1), (11, 1)], &[(20, 2)], &[(10, 0), (11, 0)])],
            &[20],
        );
        let provenance = bitmaps(&[&[11], &[10]]);
        let plans = reader.translation_plans(&provenance);
        assert!(plans[0].coverage.contains(20));
        assert!(plans[1].coverage.contains(20));
        let a = reader
            .translate_as(&provenance, 0, &[addr(10, 0), addr(11, 0)])
            .await;
        let b = reader.translate_as(&provenance, 1, &[addr(10, 0)]).await;
        assert_eq!(a, vec![None, Some(addr(20, 1))]);
        assert_eq!(b, vec![Some(addr(20, 0))]);
        let mut served: Vec<_> = a.into_iter().chain(b).flatten().collect();
        served.sort_unstable();
        assert_eq!(
            served,
            vec![addr(20, 0), addr(20, 1)],
            "each row exactly once"
        );
        // Without ownership A's stale row lands beside B's.
        assert_eq!(
            reader
                .translate_unowned(&provenance, 0, &[addr(10, 0), addr(11, 0)])
                .await,
            vec![Some(addr(20, 0)), Some(addr(20, 1))]
        );
    }

    #[tokio::test]
    async fn projected_owner_with_source_sibling_keeps_its_rows() {
        // {0, 1} -> {10, 11}. A names the projected {10} while its file still
        // holds source addresses; B names {0, 1}.
        let reader = ordered_reader(
            &[(&[(0, 1), (1, 1)], &[(10, 1), (11, 1)], &[(0, 0), (1, 0)])],
            &[10, 11],
        );
        let provenance = bitmaps(&[&[10], &[0, 1]]);
        let plans = reader.translation_plans(&provenance);
        assert_eq!(plans[0].coverage, RoaringBitmap::from_iter([10]));
        assert_eq!(plans[1].coverage, RoaringBitmap::from_iter([11]));
        let inputs = [addr(0, 0), addr(1, 0)];
        let baseline = reader.translate_unowned(&provenance, 0, &inputs).await;
        assert_eq!(baseline[0], Some(addr(10, 0)));
        let current = reader.translate_as(&provenance, 0, &inputs).await;
        assert_eq!(
            current[0],
            Some(addr(10, 0)),
            "valid projected owner's row is lost"
        );
    }

    #[tokio::test]
    async fn translated_rows_need_ownership_on_their_path() {
        let reader = merge_reader();
        // S owns {1, 10, 11}; the sibling owns {0}. Both cover F25.
        let provenance = bitmaps(&[&[1, 10, 11], &[0]]);
        let inputs = [
            addr(0, 0),
            addr(1, 0),
            addr(10, 0),
            addr(11, 0),
            addr(25, 0),
        ];
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![
                None,
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
                Some(addr(25, 0)),
            ],
            "S's row in the sibling's F0 is dropped at its start; a row S stores at F25 \
             is admitted because F25 descends from S's stored bitmap, which keeps merged \
             segments written by earlier versions readable and does not prove the row \
             originated from S"
        );
        assert_eq!(
            reader.translate_as(&provenance, 1, &inputs[..1]).await,
            vec![Some(addr(25, 0))]
        );
        // The unrestricted remap still follows every path.
        assert_eq!(
            reader.translate(&inputs, &RoaringBitmap::new(), None).await,
            vec![
                Some(addr(25, 0)),
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
                Some(addr(25, 0)),
            ]
        );
    }

    #[tokio::test]
    async fn ownership_is_checked_across_a_chain() {
        // {0} -> 20, then {20, 1} -> 25. Y owns {0}; S owns {1}.
        let reader = ordered_reader(
            &[
                (&[(0, 1)], &[(20, 1)], &[(0, 0)]),
                (&[(20, 1), (1, 1)], &[(25, 2)], &[(20, 0), (1, 0)]),
            ],
            &[25],
        );
        let provenance = bitmaps(&[&[1], &[0]]);
        let inputs = [addr(0, 0), addr(1, 0)];
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![None, Some(addr(25, 1))]
        );
        assert_eq!(
            reader.translate_as(&provenance, 1, &inputs[..1]).await,
            vec![Some(addr(25, 0))]
        );
    }

    #[tokio::test]
    async fn projected_ownership_admits_rows_by_their_final_fragment() {
        let reader = merge_reader();
        // Legacy projected metadata: the bitmap names the destinations while
        // the stored addresses are still the sources'.
        let provenance = bitmaps(&[&[24, 25]]);
        let inputs = [addr(0, 0), addr(1, 0), addr(10, 0), addr(11, 0)];
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![
                Some(addr(25, 0)),
                Some(addr(25, 1)),
                Some(addr(24, 0)),
                Some(addr(24, 1)),
            ]
        );
    }

    #[tokio::test]
    async fn split_destinations_admit_only_owned_landings() {
        // {0, 1} -> {2, 3}: F0's first two rows land in F2, its third in F3.
        let split: CompactionStep<'_> = (
            &[(0, 3), (1, 1)],
            &[(2, 2), (3, 2)],
            &[(0, 0), (0, 1), (0, 2), (1, 0)],
        );
        let provenance = bitmaps(&[&[2], &[3]]);
        let inputs = [addr(0, 0), addr(0, 2)];
        let reader = ordered_reader(&[split], &[2, 3]);
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![Some(addr(2, 0)), None]
        );
        // A further {2, 3} -> 25 keeps the verdict made at the split.
        let reader = ordered_reader(
            &[
                split,
                (
                    &[(2, 2), (3, 2)],
                    &[(25, 4)],
                    &[(2, 0), (2, 1), (3, 0), (3, 1)],
                ),
            ],
            &[25],
        );
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![Some(addr(25, 0)), None]
        );
        // Without the sibling in the group nothing is excluded; ownership
        // alone drops the path through F3.
        assert_eq!(
            reader.translate_as(&provenance[..1], 0, &inputs).await,
            vec![Some(addr(25, 0)), None]
        );
    }

    #[tokio::test]
    async fn ownership_never_restores_a_deleted_row() {
        let reader = merge_reader();
        let provenance = bitmaps(&[&[0, 99]]);
        // F0's second row was deleted; F99 has no live path.
        assert_eq!(
            reader
                .translate_as(&provenance, 0, &[addr(0, 1), addr(99, 0)])
                .await,
            vec![None, None]
        );
    }

    /// Layout written by merges of earlier versions: stored bitmap {0, 12},
    /// rows already at the live addresses {10, 11, 12} after 0 -> {10, 11}.
    const SPLIT_ZERO: CompactionStep<'static> = (&[(0, 2)], &[(10, 1), (11, 1)], &[(0, 0), (0, 1)]);
    const MERGE_TEN_ELEVEN: CompactionStep<'static> =
        (&[(10, 1), (11, 1)], &[(20, 2)], &[(10, 0), (11, 0)]);

    #[tokio::test]
    async fn merged_segments_admit_rows_at_descendants_of_their_bitmap() {
        let provenance = bitmaps(&[&[0, 12]]);
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        let reader = ordered_reader(&[SPLIT_ZERO], &[10, 11, 12]);
        assert_eq!(
            reader.translation_plans(&provenance)[0].coverage,
            RoaringBitmap::from_iter([10, 11, 12])
        );
        assert_eq!(
            reader.ledger.segment_ownership(&provenance[0]).descendants,
            RoaringBitmap::from_iter([10, 11])
        );
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            inputs.map(Some).to_vec()
        );
        // A later {10, 11} -> 20 keeps every row.
        let reader = ordered_reader(&[SPLIT_ZERO, MERGE_TEN_ELEVEN], &[12, 20]);
        assert_eq!(
            reader.translation_plans(&provenance)[0].coverage,
            RoaringBitmap::from_iter([12, 20])
        );
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![Some(addr(20, 0)), Some(addr(20, 1)), Some(addr(12, 0))]
        );
    }

    #[tokio::test]
    async fn rows_already_merged_at_a_descendant_stay_admitted() {
        // Known limitation: in a layout written by a merge of an earlier version, the reader
        // cannot tell a withdrawn-origin entry at F24 from a legitimate one; recovery is a rebuild.
        let reader = ordered_reader(
            &[
                (&[(2, 1), (3, 1)], &[(10, 1), (11, 1)], &[(2, 0), (3, 0)]),
                (&[(0, 1), (1, 1)], &[(24, 2)], &[(0, 0), (1, 0)]),
            ],
            &[10, 11, 24],
        );
        let provenance = bitmaps(&[&[0, 1, 10, 11]]);
        let inputs = [addr(10, 0), addr(11, 0), addr(24, 0), addr(24, 1)];
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            inputs.map(Some).to_vec()
        );
    }

    #[tokio::test]
    async fn a_sibling_on_a_descendant_takes_the_start() {
        // D is built directly on F10, then {10, 11} -> 20.
        let reader = ordered_reader(&[SPLIT_ZERO, MERGE_TEN_ELEVEN], &[12, 20]);
        let provenance = bitmaps(&[&[0, 12], &[10]]);
        let plans = reader.translation_plans(&provenance);
        assert_eq!(plans[0].coverage, RoaringBitmap::from_iter([12, 20]));
        assert_eq!(plans[1].coverage, RoaringBitmap::from_iter([20]));
        assert_eq!(
            reader.ledger.segment_ownership(&provenance[0]).descendants,
            RoaringBitmap::from_iter([10, 11, 20])
        );
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![None, Some(addr(20, 1)), Some(addr(12, 0))]
        );
        assert_eq!(
            reader.translate_as(&provenance, 1, &inputs[..1]).await,
            vec![Some(addr(20, 0))]
        );
    }

    #[tokio::test]
    async fn descendants_and_start_exclusion_follow_a_chain() {
        // ... then {20, 12} -> 30.
        let reader = ordered_reader(
            &[
                SPLIT_ZERO,
                MERGE_TEN_ELEVEN,
                (
                    &[(20, 2), (12, 1)],
                    &[(30, 3)],
                    &[(20, 0), (20, 1), (12, 0)],
                ),
            ],
            &[30],
        );
        let inputs = [addr(10, 0), addr(11, 0), addr(12, 0)];
        let alone = bitmaps(&[&[0, 12]]);
        assert_eq!(
            reader.translate_as(&alone, 0, &inputs).await,
            vec![Some(addr(30, 0)), Some(addr(30, 1)), Some(addr(30, 2))]
        );
        // D built directly on F11 before the two compactions.
        let provenance = bitmaps(&[&[0, 12], &[11]]);
        assert!(
            reader.translation_plans(&provenance)[0]
                .coverage
                .contains(30)
        );
        assert_eq!(
            reader.translate_as(&provenance, 0, &inputs).await,
            vec![Some(addr(30, 0)), None, Some(addr(30, 2))]
        );
        assert_eq!(
            reader.translate_as(&provenance, 1, &inputs[1..2]).await,
            vec![Some(addr(30, 1))]
        );
    }

    /// `(start, forward, reached)` of one walk.
    type Walk<'a> = (&'a [u32], bool, &'a [u32]);
    /// `(name, history, live fragments, walks)` of one ledger shape.
    type Shape<'a> = (&'a str, &'a [CompactionStep<'a>], &'a [u32], &'a [Walk<'a>]);

    #[test]
    fn reachable_follows_every_transition_on_the_path() {
        let cases: [Shape<'_>; 4] = [
            (
                "chain",
                &[
                    (&[(0, 1)], &[(1, 1)], &[(0, 0)]),
                    (&[(1, 1)], &[(2, 1)], &[(1, 0)]),
                ],
                &[2],
                &[
                    (&[0], true, &[1, 2]),
                    (&[0, 1], true, &[1, 2]),
                    (&[2], true, &[]),
                    (&[2], false, &[0, 1]),
                    (&[0], false, &[]),
                ],
            ),
            (
                "split",
                &[(&[(0, 2)], &[(1, 1), (2, 1)], &[(0, 0), (0, 1)])],
                &[1, 2],
                &[
                    (&[0], true, &[1, 2]),
                    (&[1], false, &[0]),
                    (&[1, 2], false, &[0]),
                ],
            ),
            (
                "join",
                &[(&[(0, 1), (1, 1)], &[(2, 2)], &[(0, 0), (1, 0)])],
                &[2],
                &[
                    (&[0], true, &[2]),
                    (&[0, 1], true, &[2]),
                    (&[2], false, &[0, 1]),
                ],
            ),
            (
                "diamond",
                &[
                    (&[(0, 2)], &[(1, 1), (2, 1)], &[(0, 0), (0, 1)]),
                    (&[(1, 1), (2, 1)], &[(3, 2)], &[(1, 0), (2, 0)]),
                ],
                &[3],
                &[
                    (&[0], true, &[1, 2, 3]),
                    (&[1], true, &[3]),
                    (&[1, 2], true, &[3]),
                    (&[3], false, &[0, 1, 2]),
                    (&[1], false, &[0]),
                ],
            ),
        ];
        for (shape, steps, live, walks) in cases {
            let reader = ordered_reader(steps, live);
            for &(start, forward, expected) in walks {
                assert_eq!(
                    reader
                        .ledger
                        .reachable(&start.iter().copied().collect(), forward),
                    expected.iter().copied().collect::<RoaringBitmap>(),
                    "{shape}: from {start:?}, forward: {forward}"
                );
            }
        }
    }

    #[test]
    fn reachable_expands_a_wide_transition_once() {
        const WIDTH: u32 = 2_000;
        let sources: Vec<(u32, u64)> = (0..WIDTH).map(|id| (id, 1)).collect();
        let destinations: Vec<(u32, u64)> = (WIDTH..2 * WIDTH).map(|id| (id, 1)).collect();
        let kept: Vec<(u32, u32)> = (0..WIDTH).map(|id| (id, 0)).collect();
        let reader = ordered_reader(
            &[(sources.as_slice(), destinations.as_slice(), kept.as_slice())],
            &[],
        );
        let source_ids: RoaringBitmap = (0..WIDTH).collect();
        let destination_ids: RoaringBitmap = (WIDTH..2 * WIDTH).collect();
        for (start, forward, expected) in [
            (&source_ids, true, &destination_ids),
            (&destination_ids, false, &source_ids),
        ] {
            let (reached, visits) = reader.ledger.reachable_with_visits(start, forward);
            assert_eq!(&reached, expected, "forward: {forward}");
            assert_eq!(
                visits, WIDTH as usize,
                "forward: {forward}: the transition is expanded once"
            );
        }
    }

    #[tokio::test]
    async fn segments_owning_every_start_translate_as_before() {
        let reader = merge_reader();
        let provenance = bitmaps(&[&[0, 1], &[10, 11]]);
        for (segment, inputs) in [
            (0, vec![addr(0, 0), addr(0, 1), addr(1, 0)]),
            (1, vec![addr(10, 0), addr(11, 0)]),
        ] {
            assert_eq!(
                reader.translate_as(&provenance, segment, &inputs).await,
                reader
                    .translate_unowned(&provenance, segment, &inputs)
                    .await
            );
        }
        assert_eq!(
            reader
                .translate_as(&provenance, 0, &[addr(0, 0), addr(0, 1), addr(1, 0)])
                .await,
            vec![Some(addr(25, 0)), None, Some(addr(25, 1))]
        );
    }

    #[tokio::test]
    async fn translate_rejects_a_reader_that_changes_the_batch_length() {
        let reader = merge_reader();
        let error = reader
            .ledger
            .translate(
                &reader.context(),
                &[addr(0, 0)],
                &RoaringBitmap::new(),
                None,
                |_, _| async { Ok(vec![]) },
            )
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error}");
    }
}
