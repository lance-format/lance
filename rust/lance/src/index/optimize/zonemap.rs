// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded maintenance of existing ZoneMap indices.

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

    // A merge can rebuild from source rows, so admit only whole segments.
    // Commit the reservation once at least two fit, never a partial segment.
    fn reserve_merge(
        &mut self,
        dataset: &Dataset,
        segments: &[&IndexMetadata],
        coverage: &HashMap<Uuid, &RoaringBitmap>,
        limit: usize,
    ) -> usize {
        let mut trial = *self;
        let mut count = 0;
        for (i, segment) in segments.iter().rev().take(limit).enumerate() {
            let slots = trial.fragments;
            if slots == 0 {
                break;
            }
            let bitmap = coverage[&segment.uuid];
            if !bitmap
                .iter()
                .filter(|id| dataset.fragment_bitmap().contains(*id))
                .all(|id| trial.take(dataset, id).is_some())
            {
                break;
            }
            // A retired segment still costs an index file read.
            if trial.fragments == slots {
                trial.fragments -= 1;
            }
            if i > 0 {
                count = i + 1;
                *self = trial;
            }
        }
        count
    }
}

impl ZoneMapMaintenance {
    /// Configure the thresholds for each existing ZoneMap. Refresh at `min_fragments` uncovered
    /// fragments or merge the newest `merge_segments` segments once that many
    /// have accumulated. The defaults are 8 fragments and 8 segments.
    ///
    /// A pass admits at most `max_rows` physical rows across all columns
    /// (default 1_048_576) and 64 fragment inputs. An old segment must fit
    /// as a whole, even when it can merge without a scan. Memory use also
    /// depends on the column type and zone size. For oversized fragments,
    /// increase the row budget or use [DatasetIndexExt::optimize_indices].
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
            let mut covered = RoaringBitmap::new();
            for segment in &segments {
                covered |= coverage[&segment.uuid];
            }
            let pending = live.difference_len(&covered);
            if pending >= min_fragments || segments.len() >= min_segments {
                candidates.push((name, segments, pending));
            }
        }
        // Rank by backlog, then least recently updated. Do not materialize
        // the full set of missing fragments for every indexed column.
        candidates.sort_by_key(|(_, segments, pending)| {
            (
                std::cmp::Reverse(*pending),
                segments.last().map(|s| s.dataset_version),
            )
        });
        let mut plan = OptimizeIndicesPlan {
            plan_id: Uuid::new_v4(),
            read_version: dataset.version_id(),
            tasks: Vec::new(),
            merges: Vec::new(),
        };
        let mut budget = Budget {
            rows: self.max_rows,
            fragments: FRAGMENT_LIMIT,
        };
        for (name, segments, pending) in candidates {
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
            let is_refresh_due = pending >= min_fragments;
            let mut count = 0;
            if !is_refresh_due {
                count = budget.reserve_merge(dataset, &segments, &coverage, self.merge_segments);
                if count == 0 {
                    continue;
                }
            }
            let mut pending = live.clone();
            for segment in &segments {
                pending -= coverage[&segment.uuid];
            }
            let mut fragments = Vec::with_capacity(budget.fragments);
            for id in pending {
                if budget.fragments == 0 || budget.rows == 0 {
                    break;
                }
                if let Some(fragment) = budget.take(dataset, id) {
                    fragments.push(fragment.clone());
                }
            }
            if is_refresh_due && segments.len() >= min_segments {
                count = budget.reserve_merge(dataset, &segments, &coverage, self.merge_segments);
            }
            if fragments.is_empty() && count == 0 {
                continue;
            }
            // Pass the merge suffix plus any earlier v0 segment whose raw
            // bitmap overlaps the scheduled fragments so rebuild replaces it.
            let tail_start = segments.len() - count.max(1);
            let mut inputs: Vec<_> = if dataset.manifest.uses_stable_row_ids() {
                segments[..tail_start]
                    .iter()
                    .copied()
                    .filter(|s| {
                        s.zone_coverage_requires_verification()
                            && s.fragment_bitmap
                                .as_ref()
                                .is_some_and(|b| fragments.iter().any(|f| b.contains(f.id as u32)))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            inputs.extend_from_slice(&segments[tail_start..]);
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
