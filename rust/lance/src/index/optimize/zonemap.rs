// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded maintenance of existing ZoneMap indices.

use std::collections::BTreeSet;

use super::*;
use crate::index::provenance::with_local_optimize_coverage;
use lance_table::format::is_detached_version;

/// Limits for one pass over the dataset's existing ZoneMap indices.
///
/// Install this on a [session](crate::session::Session::with_zone_map_maintenance)
/// to check the thresholds after appends. By default sessions do no maintenance.
/// Use [Self::run] to process pending work below the thresholds. To enable
/// statistics on a new column, first [create](DatasetIndexExt::create_index)
/// its ZoneMap index.
///
/// ```
/// use lance::index::optimize::ZoneMapMaintenance;
/// use lance::session::Session;
/// let session = Session::default().with_zone_map_maintenance(ZoneMapMaintenance::default());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ZoneMapMaintenance {
    min_fragments: usize,
    merge_segments: usize,
    max_rows: u64,
}

impl Default for ZoneMapMaintenance {
    fn default() -> Self {
        // Amortize a commit over a small batch of appends. Keep the
        // row budget at the default maximum size of one data file.
        Self {
            min_fragments: 8,
            merge_segments: 8,
            max_rows: 1_048_576,
        }
    }
}

#[derive(Clone, Copy)]
enum Trigger {
    Append { skip_auto_cleanup: bool },
    Explicit,
}

/// An index with work to do.
struct Candidate<'a> {
    name: String,
    segments: Vec<&'a IndexMetadata>,
    /// Live fragments that no segment holds.
    pending: RoaringBitmap,
    /// The live fragments that each segment claims.
    claims: Vec<RoaringBitmap>,
}

// Bound per-fragment overhead independently of the number of rows.
const FRAGMENT_LIMIT: usize = 64;

#[derive(Clone, Copy)]
struct Budget {
    rows: u64,
    fragments: usize,
}

impl Budget {
    fn take<'a>(&mut self, dataset: &'a Dataset, id: u32) -> Option<&'a Fragment> {
        if self.fragments == 0 {
            return None;
        }
        let fragment = dataset.manifest.fragment_by_id(u64::from(id))?;
        let rows = fragment.physical_rows? as u64;
        if rows > self.rows {
            return None;
        }
        self.rows -= rows;
        self.fragments -= 1;
        Some(fragment)
    }
}

/// The new segment that a task writes.
#[derive(Clone)]
struct Rebuild {
    budget: Budget,
    /// Positions of the segments that it replaces.
    replaced: BTreeSet<usize>,
    /// The fragments that it holds, already taken from the budget.
    fragments: RoaringBitmap,
}

impl Rebuild {
    fn new(budget: Budget) -> Self {
        Self {
            budget,
            replaced: BTreeSet::new(),
            fragments: RoaringBitmap::new(),
        }
    }

    /// Add `fragments`, or nothing if they do not fit.
    ///
    /// A commit rejects a new segment that overlaps a retained one, so this also
    /// replaces every segment that claims one of them, as a whole. That happens
    /// for a stale claim. Other segments hold what they claim and do not overlap.
    fn add(
        &mut self,
        dataset: &Dataset,
        claims: &[RoaringBitmap],
        mut fragments: RoaringBitmap,
    ) -> bool {
        let mut trial = self.clone();
        while let Some(i) = (0..claims.len())
            .find(|i| !trial.replaced.contains(i) && !claims[*i].is_disjoint(&fragments))
        {
            trial.replaced.insert(i);
            fragments |= &claims[i];
        }
        fragments -= &self.fragments;
        if !fragments
            .iter()
            .all(|id| trial.budget.take(dataset, id).is_some())
        {
            return false;
        }
        trial.fragments |= fragments;
        *self = trial;
        true
    }

    // A merge can rebuild from source rows, so admit only whole segments.
    // Commit the reservation once at least two fit, never a partial segment.
    fn merge_newest(&mut self, dataset: &Dataset, claims: &[RoaringBitmap], limit: usize) {
        let mut trial = self.clone();
        for i in (0..claims.len()).rev().take(limit) {
            if !trial.replaced.contains(&i) {
                let slots = trial.budget.fragments;
                if slots == 0 || !trial.add(dataset, claims, claims[i].clone()) {
                    break;
                }
                trial.replaced.insert(i);
                // A retired segment still costs an index file read.
                if trial.budget.fragments == slots {
                    trial.budget.fragments -= 1;
                }
            }
            if trial.replaced.len() > 1 {
                *self = trial.clone();
            }
        }
    }
}

/// The live fragments that `segment` claims. A stale segment claims more than
/// `covered`, the fragments that its file holds.
fn live_claim(
    dataset: &Dataset,
    segment: &IndexMetadata,
    covered: &RoaringBitmap,
) -> RoaringBitmap {
    let live = dataset.fragment_bitmap();
    let mut claim = covered & live.as_ref();
    if dataset.manifest.uses_stable_row_ids()
        && segment.zone_coverage_requires_verification()
        && let Some(claimed) = segment.effective_fragment_bitmap(live)
    {
        claim |= claimed;
    }
    claim
}

impl ZoneMapMaintenance {
    /// Configure the thresholds for each existing ZoneMap. Refresh at `min_fragments` uncovered
    /// fragments or merge the newest `merge_segments` segments once that many
    /// have accumulated. The defaults are 8 fragments and 8 segments.
    ///
    /// A pass admits at most `max_rows` physical rows across all columns
    /// (default 1_048_576) and 64 fragment inputs. An old segment must fit
    /// as a whole, even when it can merge without a scan. So must a segment that
    /// Lance before 11.0.0 left without some of the fragments it claims: indexing
    /// those rebuilds the whole segment. Memory use also
    /// depends on the column type and zone size. For oversized fragments,
    /// increase the row budget. Use [DatasetIndexExt::optimize_indices] for work that
    /// cannot fit or needs more than 64 fragments.
    ///
    /// ```
    /// use lance::index::optimize::ZoneMapMaintenance;
    /// let policy = ZoneMapMaintenance::new(4, 8, 1_048_576)?;
    /// # Ok::<(), lance::Error>(())
    /// ```
    pub fn new(min_fragments: usize, merge_segments: usize, max_rows: u64) -> Result<Self> {
        if min_fragments == 0 || merge_segments < 2 || max_rows == 0 {
            return Err(Error::invalid_input(format!(
                "ZoneMap maintenance requires min_fragments >= 1, merge_segments >= 2 and max_rows >= 1, got min_fragments={min_fragments}, merge_segments={merge_segments}, max_rows={max_rows}"
            )));
        }
        Ok(Self {
            min_fragments,
            merge_segments,
            max_rows,
        })
    }

    /// Run one bounded pass even below the automatic thresholds. Returns
    /// `true` if the pass published an index version. A return value of `false`
    /// means no work could be admitted, including when a fragment is too large.
    /// A retryable commit conflict gets one fresh plan if the original index
    /// identities still exist. Other errors propagate to the caller.
    ///
    /// ```
    /// use lance::{Dataset, index::optimize::ZoneMapMaintenance};
    /// # async fn refresh(dataset: &mut Dataset) -> lance::Result<()> {
    /// let changed = ZoneMapMaintenance::default().run(dataset).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn run(&self, dataset: &mut Dataset) -> Result<bool> {
        self.maintain(dataset, Trigger::Explicit).await
    }

    pub(crate) async fn after_append(dataset: &Dataset, skip_auto_cleanup: bool) {
        let Some(policy) = &dataset.session.zone_map_maintenance else {
            return;
        };
        let Ok(policy) = policy.try_lock() else {
            log::debug!("Another ZoneMap maintenance pass is active in this session");
            return;
        };
        if let Err(error) = policy
            .maintain(&mut dataset.clone(), Trigger::Append { skip_auto_cleanup })
            .await
        {
            log::warn!(
                "ZoneMap maintenance failed after append at version {}: {error}",
                dataset.version_id()
            );
        }
    }

    async fn maintain(&self, dataset: &mut Dataset, trigger: Trigger) -> Result<bool> {
        if dataset.staged_indices.is_some() || is_detached_version(dataset.version_id()) {
            return Err(Error::not_supported(
                "ZoneMap maintenance requires a committed dataset on a branch",
            ));
        }
        let indices = load_all_indices(dataset).await?;
        let names = indices
            .iter()
            .filter(|s| segment_has_zonemap_details(s))
            .map(|s| s.name.as_str())
            .collect();
        let tasks = self.plan(dataset, trigger, &indices, names).await?;
        let mut commit_config = CommitConfig::default();
        if let Trigger::Append { skip_auto_cleanup } = trigger {
            commit_config.skip_auto_cleanup = skip_auto_cleanup;
        }
        let error = match Self::publish(dataset, &tasks, &commit_config).await {
            Err(error @ Error::RetryableCommitConflict { .. }) => error,
            result => return result,
        };
        // An index name alone cannot distinguish a replacement from the
        // original. Never apply a retry to a new index under a recycled name.
        let mut latest = dataset.clone();
        latest.checkout_latest().await?;
        let indices = load_all_indices(&latest).await?;
        let mut names = HashSet::with_capacity(tasks.len());
        for task in &tasks {
            let reference = &task.reference;
            if !indices.iter().any(|s| {
                s.uuid == reference.uuid
                    && s.name == reference.name
                    && s.fields == reference.fields
                    && segment_has_zonemap_details(s)
            }) {
                return Err(error);
            }
            names.insert(reference.name.as_str());
        }
        let tasks = self.plan(&latest, trigger, &indices, names).await?;
        let published = Self::publish(&mut latest, &tasks, &commit_config).await?;
        *dataset = latest;
        Ok(published)
    }

    async fn plan(
        &self,
        dataset: &Dataset,
        trigger: Trigger,
        indices: &Arc<Vec<IndexMetadata>>,
        names: HashSet<&str>,
    ) -> Result<Vec<OptimizeIndexTask>> {
        if names.is_empty() || has_unsupported_frag_reuse_history(dataset, indices).await? {
            return Ok(Vec::new());
        }
        let tagged = indices
            .iter()
            .find(|s| lance_table::system_index::frag_reuse::metadata::is_tagged(s));
        // Check whole logical indices, including unreadable siblings. These
        // names were discovered, so keep the table-wide skip behavior.
        let groups = optimizable_indices(
            indices.iter().filter(|s| names.contains(s.name.as_str())),
            &OptimizeOptions::merge(self.merge_segments),
        )?;
        let listing = dataset.derive_index_listing(indices.clone()).await?;
        // A tagged history omits usable segments with no live rows from
        // query results. They still define an index we can refresh.
        let empty = RoaringBitmap::new();
        let coverage = listing
            .indices
            .iter()
            .filter_map(|s| s.fragment_bitmap.as_ref().map(|b| (s.uuid, b)))
            .chain(listing.empty_segments.iter().map(|id| (*id, &empty)))
            .collect::<HashMap<_, _>>();
        let live = dataset.fragment_bitmap().as_ref();
        let mut candidates = Vec::with_capacity(groups.len());
        let (min_fragments, min_segments) = match trigger {
            Trigger::Append { .. } => (self.min_fragments as u64, self.merge_segments),
            Trigger::Explicit => (1, 2),
        };
        let full_budget = Budget {
            rows: self.max_rows,
            fragments: FRAGMENT_LIMIT,
        };
        for (name, segments) in groups {
            if listing.unverifiable.contains(&name) {
                log::warn!("Skipping ZoneMap '{name}': could not verify segment coverage");
                continue;
            }
            // The query listing translates remapped fragment addresses.
            // Missing coverage is not proof that a fragment is unindexed.
            if !segments
                .iter()
                .all(|s| segment_has_zonemap_details(s) && coverage.contains_key(&s.uuid))
            {
                continue;
            }
            let mut pending = live.clone();
            for segment in &segments {
                pending -= coverage[&segment.uuid];
            }
            let claims = segments
                .iter()
                .map(|s| live_claim(dataset, s, coverage[&s.uuid]))
                .collect::<Vec<_>>();
            // Indexing a pending fragment that a stale segment claims rebuilds
            // the whole segment. If no pass can admit that, do not count it as
            // backlog, or every append would reach the threshold.
            for claim in &claims {
                if !claim.is_disjoint(&pending)
                    && !Rebuild::new(full_budget).add(dataset, &claims, claim.clone())
                {
                    pending -= claim;
                }
            }
            if pending.len() >= min_fragments || segments.len() >= min_segments {
                candidates.push(Candidate {
                    name,
                    segments,
                    pending,
                    claims,
                });
            }
        }
        // Rank by backlog, then least recently updated.
        candidates.sort_by_key(|candidate| {
            (
                std::cmp::Reverse(candidate.pending.len()),
                candidate.segments.last().map(|s| s.dataset_version),
            )
        });
        let mut plan = OptimizeIndicesPlan {
            plan_id: Uuid::new_v4(),
            read_version: dataset.version_id(),
            tasks: Vec::new(),
            merges: Vec::new(),
        };
        let mut budget = full_budget;
        for candidate in candidates {
            let Candidate {
                name,
                segments,
                pending,
                claims,
            } = candidate;
            if budget.fragments == 0 {
                break;
            }
            if let Some(reason) =
                optimization_unavailable_reason(dataset, &segments, tagged, true).await?
            {
                log::warn!("Skipping ZoneMap '{name}': {reason}");
                continue;
            }
            // Reserve for the triggering operation first. A few pending
            // rows below the threshold must not crowd out a due merge.
            let is_refresh_due = pending.len() >= min_fragments;
            let mut rebuild = Rebuild::new(budget);
            if !is_refresh_due {
                rebuild.merge_newest(dataset, &claims, self.merge_segments);
                if rebuild.replaced.is_empty() {
                    continue;
                }
            }
            for id in &pending {
                if rebuild.budget.fragments == 0 || rebuild.budget.rows == 0 {
                    break;
                }
                if !rebuild.fragments.contains(id) {
                    rebuild.add(dataset, &claims, RoaringBitmap::from_iter([id]));
                }
            }
            if is_refresh_due && segments.len() >= min_segments {
                rebuild.merge_newest(dataset, &claims, self.merge_segments);
            }
            budget = rebuild.budget;
            let fragments = (&pending & &rebuild.fragments)
                .iter()
                .filter_map(|id| dataset.manifest.fragment_by_id(u64::from(id)).cloned())
                .collect::<Vec<_>>();
            let count = rebuild.replaced.len();
            if fragments.is_empty() && count == 0 {
                continue;
            }
            // Without a segment to replace, pass the latest one for reference.
            let mut inputs = rebuild
                .replaced
                .iter()
                .map(|i| segments[*i])
                .collect::<Vec<_>>();
            if inputs.is_empty() {
                inputs.extend(segments.last());
            }
            if tagged.is_some() || inputs.iter().any(|s| s.fragment_bitmap.is_none()) {
                plan_unsplit_index(
                    &mut plan,
                    dataset,
                    &name,
                    &inputs,
                    fragments,
                    &OptimizeOptions::merge(count),
                    false,
                )
                .await?;
                continue;
            }
            if !fragments.is_empty() || count > 1 {
                let selected = inputs[..count].to_vec();
                rebuild::plan_single_scalar(&mut plan, dataset, &inputs, selected, &fragments)
                    .await?;
            }
        }
        Ok(plan.tasks)
    }

    async fn publish(
        dataset: &mut Dataset,
        tasks: &[OptimizeIndexTask],
        config: &CommitConfig,
    ) -> Result<bool> {
        if tasks.is_empty() {
            return Ok(false);
        }
        with_local_optimize_coverage(async {
            let mut output = Vec::with_capacity(tasks.len());
            for task in tasks {
                output.extend(task.execute(dataset).await?);
            }
            // Empty commits can advance MemWAL bookkeeping. This pass only
            // publishes index results.
            if output.is_empty() {
                return Ok(false);
            }
            commit_optimize_indices_with_config(
                dataset,
                output,
                &OptimizeOptions::default(),
                config,
            )
            .await?;
            Ok(true)
        })
        .await
    }
}
