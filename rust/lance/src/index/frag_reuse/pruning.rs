// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use datafusion_expr::Expr;
use lance_core::Result;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::format::IndexMetadata;
use lance_table::system_index::is_system_index;
use tokio::sync::OnceCell;

use super::{FriQueryPlan, fri_query_plan_for_listing};
use crate::Dataset;
use crate::index::frag_reuse_reader::FragmentReuseIndex;
use crate::index::segment::segment_has_vector_details;
use crate::index::vector::details::{infer_missing_vector_details, needs_vector_details_inference};

/// A request-local query view. FRI derives coverage among siblings of one
/// logical name, so excluding whole names preserves every retained group's
/// provenance, ownership and remapping fingerprints.
pub struct ScopedPruningIndices {
    pub(crate) stored: Arc<Vec<IndexMetadata>>,
    pub(crate) indices: Arc<Vec<IndexMetadata>>,
    pub(super) unverifiable: BTreeSet<String>,
    pub(super) from_cached_listing: bool,
    plan: OnceCell<Arc<FriQueryPlan>>,
}

impl ScopedPruningIndices {
    pub(crate) async fn load(
        dataset: &Dataset,
        filter: &Expr,
        ignored: &HashSet<String>,
    ) -> Result<Option<Self>> {
        if ignored.is_empty() {
            return Ok(None);
        }
        let table = dataset.table_view();
        table.ensure_branch_exists_for_index_read().await?;
        let stored = match &dataset.staged_indices {
            Some(staged) => staged.metadata.clone(),
            // Only the complete manifest and legacy FRI coverage may enter
            // the table caches. Defer file-based type inference until after selection.
            None => lance_table_runtime::commit::load_all_indices(&table.to_table(), None).await?,
        };
        if !stored
            .iter()
            .any(|i| !is_system_index(i) && ignored.contains(&i.name))
        {
            return Ok(None);
        }
        // Neither pruning nor split sizing uses a vector index. A legacy vector marker
        // already identifies the family without reading IVF or quantizer configuration.
        // A pre-details entry on a vector field is ambiguous: keep it when its key
        // could route this predicate, or when a scalar sibling needs its provenance.
        let columns = filter.column_refs();
        let scalar_names: HashSet<_> = stored
            .iter()
            .filter(|i| !ignored.contains(&i.name) && !segment_has_vector_details(i))
            .filter(|i| {
                !needs_vector_details_inference(i, dataset.schema())
                    || dataset.index_key_referenced(i, &columns)
            })
            .map(|i| i.name.as_str())
            .collect();
        let keep = |index: &IndexMetadata| {
            is_system_index(index) || scalar_names.contains(index.name.as_str())
        };
        let full = match dataset.query_listing_cache() {
            Some((cache, key)) => cache
                .get_with_key(&key)
                .await
                .filter(|full| !full.retry_derivation),
            None => None,
        };
        let mut retained: Vec<_> = stored.iter().filter(|index| keep(index)).cloned().collect();
        if dataset.staged_indices.is_none() {
            if let Some(full) = &full {
                // Query coverage may have been projected through FRI. Only the inferred
                // type of the very same segment can be copied back to its stored entry.
                let mut missing: HashMap<_, _> = retained
                    .iter_mut()
                    .filter(|i| needs_vector_details_inference(i, dataset.schema()))
                    .map(|i| ((i.name.as_str(), i.uuid), &mut i.index_details))
                    .collect();
                for index in full.indices.iter() {
                    if missing.is_empty() {
                        break;
                    }
                    if let Some(details) = missing.remove(&(index.name.as_str(), index.uuid)) {
                        *details = index.index_details.clone();
                    }
                }
            }
            infer_missing_vector_details(dataset, &mut retained).await;
        }
        let stored = Arc::new(retained);
        let (indices, unverifiable, from_cached_listing) = if let Some(full) = full {
            (
                Arc::new(
                    full.indices
                        .iter()
                        .filter(|index| keep(index))
                        .cloned()
                        .collect(),
                ),
                BTreeSet::new(),
                true,
            )
        } else {
            let listing = dataset.derive_index_listing(stored.clone()).await?;
            (listing.indices, listing.unverifiable, false)
        };
        Ok(Some(Self {
            stored,
            indices,
            unverifiable,
            from_cached_listing,
            plan: OnceCell::new(),
        }))
    }

    pub(crate) async fn tagged_plan(
        &self,
        dataset: &Dataset,
        selected: &[&IndexMetadata],
    ) -> Result<Option<&FriQueryPlan>> {
        let Some(fri) = self
            .stored
            .iter()
            .find(|i| i.name == FRAG_REUSE_INDEX_NAME && i.index_version == 1)
        else {
            return Ok(None);
        };
        // Fragment pruning does not select address-keyed FTS for a search.
        // All its leaves therefore use the same (withdrawal-free) plan.
        let plan = self
            .plan
            .get_or_try_init(|| async {
                let mapping = FragmentReuseIndex::open(dataset, fri).await?;
                fri_query_plan_for_listing(
                    dataset,
                    fri,
                    &self.stored,
                    &mapping,
                    selected,
                    Some(self),
                )
                .await
            })
            .await?;
        Ok(Some(plan))
    }
}
