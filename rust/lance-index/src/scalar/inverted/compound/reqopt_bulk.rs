// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Root collection for a single required posting with two or three optional
//! postings. Every collected candidate must match the required posting.

use super::{
    CollectionStatus, FtsQuery, LoadedLeaf, MetricsCollector, PreparedLeaf, Result, ScoredRow,
    TopKCollector, WandDocuments,
};
use std::ops::ControlFlow;

use crate::scalar::inverted::wand::reqopt;

#[cfg(test)]
thread_local! {
    pub(super) static DISPATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
tokio::task_local! {
    pub(super) static DISPATCH_OBSERVER: std::sync::Arc<std::sync::atomic::AtomicBool>;
}

#[derive(Clone, Copy)]
pub(super) struct Eligible(());

pub(super) fn query_eligibility(query: &FtsQuery, leaves: &[PreparedLeaf]) -> Option<Eligible> {
    let FtsQuery::Boolean(query) = query else {
        return None;
    };
    let [FtsQuery::Match(required)] = query.must.as_slice() else {
        return None;
    };
    // Preparation visits SHOULD before MUST. Each child contributes one
    // single-token leaf, and unit boosts let the scorer sum raw leaf scores.
    (query.must_not.is_empty()
        && matches!(query.should.len(), 2 | 3)
        && query.should.iter().all(|query| {
            matches!(query, FtsQuery::Match(optional)
                if optional.column == required.column && optional.boost == 1.0)
        })
        && required.boost == 1.0
        && leaves.iter().all(|leaf| {
            leaf.params.phrase_slop.is_none()
                && !leaf.params.expands_vocabulary()
                && leaf.params.wand_factor == 1.0
                && leaf.query.tokens().len() == 1
        })
        // Repeated terms contribute separate scores but do not add candidate
        // documents. Counting the same posting twice can inflate the cost
        // estimate and prevent intersection from a single active SHOULD.
        && leaves.iter().enumerate().all(|(i, leaf)| {
            let term = leaf.query.tokens().get_token(0);
            leaves[..i].iter().all(|prev| prev.query.tokens().get_token(0) != term)
        }))
    .then_some(Eligible(()))
}

pub(super) fn eligible_required_cost(leaves: &[LoadedLeaf]) -> Option<usize> {
    reqopt::eligible_required_cost(leaves.iter().map(|leaf| leaf.postings.as_slice()))
}

pub(super) fn collect<D: WandDocuments, K: Copy + Ord>(
    documents: &D,
    mut leaves: Vec<LoadedLeaf>,
    required_cost: usize,
    metrics: &dyn MetricsCollector,
    collector: &mut TopKCollector<K>,
    mut map_document: impl FnMut(u64) -> Result<Option<K>>,
) -> Result<CollectionStatus> {
    if collector.limit == 0 {
        return Ok(CollectionStatus::Complete);
    }
    #[cfg(test)]
    {
        DISPATCHED.set(true);
        if let Some(observer) = &collector.competitive_score.reqopt_dispatch_observer {
            observer.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    // Compound leaf preparation visits SHOULD before MUST.
    let (required, optional) = leaves.split_last_mut().expect("eligible required leaf");
    collector.reserve_for_cost(documents.visible_cost_upper_bound().min(required_cost));
    let competitive_score = collector.competitive_score.clone();
    let outcome = reqopt::score(
        documents,
        (&mut required.postings[0], required.scorer.as_ref()),
        optional
            .iter_mut()
            .map(|leaf| (&mut leaf.postings[0], leaf.scorer.as_ref())),
        metrics,
        || competitive_score.get(),
        |key, score| {
            let score = super::checked_score(score, "required-plus-optional FTS scorer")?;
            if score >= competitive_score.get()
                && let Some(row_id) = map_document(key)?
                && collector.insert(ScoredRow { row_id, score })
                    == CollectionStatus::ScoreFloorOverflow
            {
                return Ok(ControlFlow::Break(()));
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    Ok(if outcome.is_break() {
        CollectionStatus::ScoreFloorOverflow
    } else {
        CollectionStatus::Complete
    })
}
