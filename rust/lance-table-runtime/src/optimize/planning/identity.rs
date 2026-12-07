// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap};

use lance_core::{Error, Result};
use lance_table::format::Fragment;
use lance_table::format::clustering::{
    IDENTITY_VALUE_KEY, IdentityClusteringProvider, IdentityKeyValue,
};

use super::{
    CompactionGroup, CompactionOptions, CompactionPlanningResultWithOutputBases, CompactionScope,
    DefaultCompactionPlanner, SourceBudgetMode, SourceBudgetSummary,
};
use crate::Table;
use crate::optimize::CompactionHooks;

impl DefaultCompactionPlanner {
    pub(super) fn identity_compaction_groups(
        &self,
        dataset: &Table,
        provider: &IdentityClusteringProvider,
    ) -> Result<Vec<(CompactionGroup, Option<u32>)>> {
        let mut partitions = BTreeMap::<(usize, IdentityKeyValue), Vec<Fragment>>::new();
        let mut run = 0;
        for fragment in dataset.manifest.fragments.iter() {
            if u32::try_from(fragment.id).is_ok_and(|id| self.excluded_fragment_ids.contains(id)) {
                // Exclusions remain hard boundaries, including between two
                // fragments with the same key.
                run += 1;
                continue;
            }
            let key = provider.fragment_value(fragment)?;
            partitions
                .entry((run, key))
                .or_default()
                .push(fragment.clone());
        }
        partitions
            .into_iter()
            .map(|((_, key), mut fragments)| {
                fragments.sort_unstable_by_key(|fragment| fragment.id);
                let group = CompactionGroup {
                    fragments,
                    output_clustering_id: Some(provider.clustering_id()),
                    output_metadata: HashMap::from([(
                        IDENTITY_VALUE_KEY.into(),
                        key.to_canonical_string(),
                    )]),
                };
                Ok((group, provider.route_for(&key)?))
            })
            .collect()
    }

    /// Plan row rewrites within each verified identity key, with labels and
    /// output bases. Returns `Ok(None)` for tables without an active identity
    /// provider.
    pub async fn plan_identity_clustered_with_output_bases_and_hooks(
        &self,
        dataset: &Table,
        hooks: &CompactionHooks<'_>,
    ) -> Result<Option<CompactionPlanningResultWithOutputBases>> {
        if self.options.scope == CompactionScope::RepackColumns {
            return Err(Error::invalid_input(
                "identity compaction output-base plans require row rewrites",
            ));
        }
        let Some(provider) =
            IdentityClusteringProvider::from_manifest_for_write(&dataset.manifest)?
        else {
            return Ok(None);
        };
        let groups = self.identity_compaction_groups(dataset, &provider)?;
        self.plan_groups_with_output_bases_and_hooks(dataset, groups, hooks)
            .await
            .map(Some)
    }
}

impl SourceBudgetSummary {
    /// Apply the remaining run budget to column repacks after identity rewrites.
    /// Compaction admits rewrites first. Soft admission of an oversized first
    /// task applies only if no task was selected in the rewrite phase.
    #[doc(hidden)]
    pub fn remaining_repack_options(
        &self,
        mut options: CompactionOptions,
    ) -> Option<CompactionOptions> {
        if options.scope != CompactionScope::All
            || options.max_data_files_per_fragment.is_none()
            || self.budget_exhausted()
        {
            return None;
        }
        if self.selected_tasks > 0 {
            options.max_source_fragments = options
                .max_source_fragments
                .map(|limit| limit.saturating_sub(self.selected_source_fragments));
            options.max_source_rows = options
                .max_source_rows
                .map(|limit| limit.saturating_sub(self.selected_source_rows));
            if let Some(limit) = options.max_source_bytes {
                options.max_source_bytes = Some(limit.saturating_sub(self.selected_source_bytes?));
            }
            if options.max_source_fragments == Some(0)
                || options.max_source_rows == Some(0)
                || options.max_source_bytes == Some(0)
            {
                return None;
            }
            options.source_budget_mode = SourceBudgetMode::Hard;
        }
        options.scope = CompactionScope::RepackColumns;
        Some(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_repack_uses_remaining_run_budget() {
        let options = CompactionOptions {
            max_data_files_per_fragment: Some(2),
            max_source_fragments: Some(5),
            max_source_rows: Some(100),
            max_source_bytes: Some(1000),
            source_budget_mode: SourceBudgetMode::Soft,
            ..Default::default()
        };
        let mut rewrites = SourceBudgetSummary {
            candidate_tasks: 1,
            selected_tasks: 1,
            selected_source_fragments: 3,
            selected_source_rows: 40,
            selected_source_bytes: Some(500),
            ..Default::default()
        };
        let repacks = rewrites.remaining_repack_options(options.clone()).unwrap();
        assert_eq!(repacks.scope, CompactionScope::RepackColumns);
        assert_eq!(repacks.max_source_fragments, Some(2));
        assert_eq!(repacks.max_source_rows, Some(60));
        assert_eq!(repacks.max_source_bytes, Some(500));
        assert_eq!(repacks.source_budget_mode, SourceBudgetMode::Hard);

        rewrites.selected_source_fragments = 5;
        assert!(rewrites.remaining_repack_options(options.clone()).is_none());
        rewrites.selected_source_fragments = 3;
        rewrites.candidate_tasks = 2;
        assert!(rewrites.remaining_repack_options(options).is_none());
    }
}
