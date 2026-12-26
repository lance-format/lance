// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Coordinate B-tree merges across the physical boundaries that split file compaction runs.
//!
//! Each index contributes constraints to one shared array in manifest order.
//! After sorting the segments of each index by their first live fragment, the
//! range search takes O(F log F) time for F fragments and O(F) scratch space.

use std::ops::Range;

use super::*;
use crate::index::provenance::with_local_optimize_coverage;
use crate::index::segment::segment_has_btree_details;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::format::is_detached_version;

/// Limits for one coordinated merge of existing B-tree segments.
///
/// Each limit applies separately to each index being merged. A single segment
/// covering the chosen range stays in place and consumes no merge budget.
///
/// ```
/// use lance::{Dataset, Result, index::optimize::BTreeMergeOptions};
/// # async fn example(dataset: &mut Dataset) -> Result<()> {
/// let options = BTreeMergeOptions {
///     max_rows: 1_000_000,
///     max_bytes: 64 * 1024 * 1024,
///     max_segments: 8,
/// };
/// let plan = options.plan(dataset).await?;
/// assert!(plan.tasks.is_empty()); // Only existing segments are merged.
/// let committed = options.execute(dataset).await?;
/// assert_eq!(committed, !plan.merges.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BTreeMergeOptions {
    /// Positive limit on physical rows in the selected live fragments, including deleted rows.
    pub max_rows: u64,
    /// Positive limit on total recorded file bytes of the input segments of one merge.
    pub max_bytes: u64,
    /// Maximum input segments of one merge. Must be at least two.
    pub max_segments: usize,
}

impl BTreeMergeOptions {
    /// Plan one contiguous range in manifest order without writing any files.
    ///
    /// Every B-tree segment touching the range must fit entirely inside it.
    /// Prefer the range that removes the most boundaries between neighboring
    /// fragments, breaking ties by manifest order. Other index types keep
    /// their boundaries. File compaction still applies its own size and
    /// eligibility checks.
    ///
    /// Requires a committed branch snapshot with disjoint, full B-tree coverage
    /// and recorded file sizes. B-trees on stable-row-ID tables must store
    /// row addresses. Fragment reuse and data overlays are unsupported. An empty
    /// plan means no boundary can be removed within the limits. Debug logging
    /// identifies segments changing at the first remaining B-tree boundary.
    pub async fn plan(&self, dataset: &Dataset) -> Result<OptimizeIndicesPlan> {
        if self.max_rows == 0 || self.max_bytes == 0 || self.max_segments < 2 {
            return Err(Error::invalid_input(format!(
                "B-tree merges require positive row and byte limits and at least two input segments, got {self:?}"
            )));
        }
        if dataset.staged_indices.is_some() || is_detached_version(dataset.version_id()) {
            return Err(Error::not_supported(
                "Coordinated B-tree merges require a committed dataset on a branch",
            ));
        }
        let indices = load_all_indices(dataset).await?;
        if indices.iter().any(|s| s.name == FRAG_REUSE_INDEX_NAME)
            || scalar::merge::has_overlay_files(dataset)
        {
            return Err(Error::not_supported(
                "Coordinated B-tree merges require a dataset without fragment reuse or data overlays",
            ));
        }
        let mut groups = BTreeMap::new();
        for segment in indices.iter().filter(|s| !is_system_index(s)) {
            groups
                .entry(segment.name.as_str())
                .or_insert_with(Vec::new)
                .push(segment);
        }
        let fragments = dataset.fragments();
        let mut positions = HashMap::with_capacity(fragments.len());
        for (pos, fragment) in fragments.iter().enumerate() {
            let id = u32::try_from(fragment.id).map_err(|_| {
                Error::not_supported(format!(
                    "Fragment {} cannot be represented in index coverage",
                    fragment.id
                ))
            })?;
            positions.insert(id, pos);
        }
        let mut cuts = (0..fragments.len())
            .map(|pos| Cut {
                owner_start: pos,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let mut columns = Vec::with_capacity(groups.len());
        for (name, segments) in groups {
            let column = self.constrain(
                name,
                &segments,
                &positions,
                &mut cuts,
                dataset.manifest.uses_stable_row_ids(),
            )?;
            if !column.is_empty() {
                columns.push(column);
            }
        }

        let mut plan = OptimizeIndicesPlan {
            plan_id: Uuid::new_v4(),
            read_version: dataset.manifest.version,
            tasks: Vec::new(),
            merges: Vec::new(),
        };
        if columns.is_empty() {
            return Ok(plan);
        }
        let Some(range) = best_range(fragments, &cuts, self.max_rows)? else {
            if log::log_enabled!(log::Level::Debug)
                && let Some(split) = cuts.iter().position(|cut| cut.changed)
            {
                let left = fragments[split - 1].id as u32;
                let right = fragments[split].id as u32;
                let owners = indices
                    .iter()
                    .filter(|s| !is_system_index(s))
                    .filter_map(|s| {
                        let coverage = s.fragment_bitmap.as_ref()?;
                        (coverage.contains(left) != coverage.contains(right))
                            .then(|| (&s.name, s.uuid, coverage.iter().take(8).collect::<Vec<_>>()))
                    })
                    .take(8)
                    .collect::<Vec<_>>();
                log::debug!(
                    "No whole-segment range fits {self:?}. First B-tree boundary between fragments \
                    {left} and {right}, changing segments (up to 8, first 8 fragment IDs each): {owners:?}"
                );
            }
            return Ok(plan);
        };
        for column in columns {
            let inputs = &column[column.partition_point(|s| s.first < range.start)
                ..column.partition_point(|s| s.first < range.end)];
            if inputs.len() > 1 {
                plan.merges.push(OptimizeIndexMerge {
                    plan_id: plan.plan_id,
                    read_version: plan.read_version,
                    group: plan.merges.len() as u32,
                    old_segments: inputs.iter().map(|s| s.segment.clone()).collect(),
                    replaces: Vec::new(),
                });
            }
        }
        Ok(plan)
    }

    /// Plan one pass from the current snapshot and publish all changed indices
    /// in a single transaction only after every merge succeeds. Returns `true`
    /// if the pass committed a version and `false` for an empty plan.
    pub async fn execute(&self, dataset: &mut Dataset) -> Result<bool> {
        let plan = self.plan(dataset).await?;
        if plan.merges.is_empty() {
            return Ok(false);
        }
        with_local_optimize_coverage(async {
            let mut results = Vec::with_capacity(plan.merges.len());
            for merge in plan.merges {
                let result = merge.execute(dataset, &[]).await?.ok_or_else(|| {
                    Error::internal(format!(
                        "B-tree merge group {} produced no output",
                        merge.group
                    ))
                })?;
                results.push(result);
            }
            commit_optimize_indices(dataset, results, &OptimizeOptions::default()).await?;
            Ok(true)
        })
        .await
    }

    // Project one index onto the common set of cuts. A segment can cover
    // non-adjacent fragments, and fragment IDs need not be in manifest order.
    fn constrain<'a>(
        &self,
        name: &str,
        segments: &[&'a IndexMetadata],
        positions: &HashMap<u32, usize>,
        cuts: &mut [Cut],
        uses_stable_row_ids: bool,
    ) -> Result<Vec<Input<'a>>> {
        let is_btree = segments.iter().any(|s| segment_has_btree_details(s));
        if is_btree
            && !segments
                .iter()
                .map(|s| (&s.fields, s.index_version))
                .all_equal()
        {
            return Err(Error::not_supported(format!(
                "Index '{name}' mixes B-tree fields or index versions"
            )));
        }
        let mut owners = vec![None; cuts.len()];
        let mut inputs = Vec::with_capacity(segments.len());
        for (number, &segment) in segments.iter().enumerate() {
            // New B-trees on ordinary tables use the row-ID version.
            // Only stable-ID tables distinguish IDs from addresses.
            if is_btree
                && (!segment_has_btree_details(segment)
                    || !index_is_usable(segment)
                    || segment.index_details.is_none()
                    || segment.index_version < 0
                    || segment.fields.len() != 1
                    || !segment.covering_fields.is_empty()
                    || (uses_stable_row_ids && !segment.results_are_row_addrs()))
            {
                return Err(Error::not_supported(format!(
                    "Cannot coordinate index '{name}': unsupported B-tree segment {}",
                    segment.uuid
                )));
            }
            let coverage = segment.fragment_bitmap.as_ref().ok_or_else(|| {
                Error::not_supported(format!(
                    "Index '{name}' segment {} has no fragment bitmap",
                    segment.uuid
                ))
            })?;
            let owner = if is_btree { inputs.len() } else { number };
            let mut first = cuts.len();
            let mut end = 0;
            for id in coverage.iter() {
                let Some(&pos) = positions.get(&id) else {
                    continue;
                };
                if owners[pos].replace(owner).is_some() {
                    return Err(Error::not_supported(format!(
                        "Overlapping segments of index '{name}' cover fragment {id}"
                    )));
                }
                first = first.min(pos);
                end = end.max(pos + 1);
            }
            if is_btree && first < end {
                cuts[first].owner_end = cuts[first].owner_end.max(end);
                let files = segment
                    .files
                    .as_ref()
                    .filter(|files| !files.is_empty())
                    .ok_or_else(|| {
                        Error::not_supported(format!(
                            "Index '{name}' segment {} has no recorded file sizes",
                            segment.uuid
                        ))
                    })?;
                let bytes = files.iter().map(|file| u128::from(file.size_bytes)).sum();
                inputs.push(Input {
                    first,
                    bytes,
                    segment,
                });
            }
        }
        if is_btree {
            for (cut, &owner) in cuts.iter_mut().zip(&owners) {
                let Some(owner) = owner else {
                    return Err(Error::not_supported(format!(
                        "Coordinated merge requires full fragment coverage for B-tree index '{name}'"
                    )));
                };
                cut.owner_start = cut.owner_start.min(inputs[owner].first);
            }
        }
        for (pos, pair) in owners.windows(2).enumerate() {
            if pair[0] != pair[1] {
                if is_btree {
                    cuts[pos + 1].changed = true;
                } else {
                    // An untouched index would still split a compaction here.
                    cuts[pos + 1].min_start = pos + 1;
                }
            }
        }

        // A legal range includes every segment starting inside it. Once a
        // prefix exceeds either limit, later ends cannot make it fit again.
        // A lone segment stays untouched even if it exceeds the byte limit.
        inputs.sort_unstable_by_key(|s| s.first);
        let mut left = 0;
        let mut bytes = 0u128;
        for (right, input) in inputs.iter().enumerate() {
            bytes += input.bytes;
            while left < right
                && (right - left + 1 > self.max_segments || bytes > u128::from(self.max_bytes))
            {
                let cut = &mut cuts[input.first];
                cut.min_start = cut.min_start.max(inputs[left].first + 1);
                bytes -= inputs[left].bytes;
                left += 1;
            }
        }
        Ok(inputs)
    }
}

struct Input<'a> {
    first: usize,
    bytes: u128,
    segment: &'a IndexMetadata,
}

/// Constraints contributed by all indices at one manifest position.
#[derive(Default)]
struct Cut {
    /// Earliest fragment owned by any B-tree segment covering this position.
    owner_start: usize,
    /// Exclusive end of the furthest segment starting here.
    owner_end: usize,
    /// A range including this position cannot start earlier than this.
    min_start: usize,
    /// A B-tree changes owners just before this fragment.
    changed: bool,
}

// A window must contain every occurrence of each segment it touches.
// A segment covering just 0 and 3 allows a merge of 1 and 2. It rules out
// starting at 0 until we reach 3, then rules out starts at 1, 2 and 3.
fn best_range(fragments: &[Fragment], cuts: &[Cut], max_rows: u64) -> Result<Option<Range<usize>>> {
    let mut starts = Vec::with_capacity(fragments.len());
    let mut open = Vec::new();
    let (mut earliest, mut changes, mut rows) = (0, 0, 0u128);
    let (mut best, mut score) = (None, 0);
    for (pos, (fragment, cut)) in fragments.iter().zip(cuts).enumerate() {
        changes += usize::from(cut.changed);
        starts.push((pos, rows, changes));
        while starts
            .last()
            .is_some_and(|&(start, _, _)| start > cut.owner_start)
        {
            starts.pop();
        }

        // No start at or before the newest unfinished segment can be used yet.
        if cut.owner_end > pos + 1 {
            open.push((pos, cut.owner_end));
        }
        while open.last().is_some_and(|&(_, end)| end <= pos + 1) {
            open.pop();
        }
        earliest = earliest.max(cut.min_start);
        let limit = open
            .last()
            .map_or(earliest, |&(start, _)| earliest.max(start + 1));
        rows += fragment.physical_rows.ok_or_else(|| {
            Error::not_supported(format!(
                "Missing physical row count for fragment {}",
                fragment.id
            ))
        })? as u128;
        // The earliest eligible start removes at least as many boundaries
        // as any later one. Both the position and the row prefix are ordered.
        let offset = starts.partition_point(|&(start, before, _)| {
            start < limit || rows - before > u128::from(max_rows)
        });
        if let Some(&(start, _, prior)) = starts.get(offset)
            && changes - prior > score
        {
            score = changes - prior;
            best = Some(start..pos + 1);
        }
    }
    Ok(best)
}
