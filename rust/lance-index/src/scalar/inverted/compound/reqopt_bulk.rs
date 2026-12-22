// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Root collection for a single distinct required term and up to three optional terms.

use super::{
    CollectionStatus, FtsQuery, LoadedLeaf, MetricsCollector, Operator, PreparedLeaf, Result,
    ScoredRow, TopKCollector, WandDocuments,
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
pub(super) struct Eligible {
    layout: reqopt::Layout,
    grouped: bool,
}

pub(super) fn query_eligibility(query: &FtsQuery, leaves: &[PreparedLeaf]) -> Option<Eligible> {
    let FtsQuery::Boolean(query) = query else {
        return None;
    };
    let FtsQuery::Match(required) = query.must.first()? else {
        return None;
    };
    if !query.must_not.is_empty()
        || !matches!(query.must.len(), 1..=3)
        || !matches!(query.should.len(), 1..=reqopt::MAX_OPTIONAL_TERMS)
        || leaves.len() != query.must.len() + query.should.len()
        || !query.should.iter().chain(&query.must).all(|clause| {
            matches!(clause, FtsQuery::Match(term)
                if term.column == required.column && term.boost == 1.0)
        })
        || !leaves.iter().all(|leaf| {
            leaf.params.phrase_slop.is_none()
                && !leaf.params.expands_vocabulary()
                && leaf.params.wand_factor == 1.0
        })
    {
        return None;
    }
    // Preparation visits SHOULD before MUST. With exactly two leaves,
    // the nonempty clause lists above must each contain one Match.
    // A single OR leaf has the same optional subtotal as its terms in
    // separate SHOULD clauses. Multiple multi-term leaves would change
    // the f32 parentheses. Keep the original scorer on every posting.
    if let [optional, driver] = leaves
        && optional.query.tokens().len() > 1
    {
        let tokens = optional.query.tokens();
        let required = driver.query.tokens();
        if optional.operator != Operator::Or
            || tokens.len() > reqopt::MAX_OPTIONAL_TERMS
            || required.len() != 1
        {
            return None;
        }
        let mut layout = reqopt::Layout::new(1);
        for i in 0..tokens.len() {
            let term = tokens.get_token(i);
            if term == required.get_token(0)
                || (0..i).any(|j| tokens.get_token(j) == term)
                || (i > 0
                    && (tokens.position(i) <= tokens.position(i - 1)
                        || tokens.term_group(i) <= tokens.term_group(i - 1)))
            {
                return None;
            }
            layout.push_new();
        }
        return Some(Eligible {
            layout,
            grouped: true,
        });
    }
    if !leaves.iter().all(|leaf| leaf.query.tokens().len() == 1) {
        return None;
    }
    // A scorer can be supplied per leaf, so matching token text alone does not imply that
    // two occurrences can reuse a score or its impact bound.
    let (optional, must) = leaves.split_at(query.should.len());
    let driver = must.last()?;
    fn token(leaf: &PreparedLeaf) -> &str {
        leaf.query.tokens().get_token(0)
    }
    // Keep the ordinary single-MUST, single-SHOULD scorer unless both
    // clauses share the same posting.
    if leaves.len() == 2 && token(&optional[0]) != token(driver) {
        return None;
    }
    let same_stats = |a: &PreparedLeaf, b: &PreparedLeaf| {
        let term = token(a);
        let (a, b) = (a.query.scorer(), b.query.scorer());
        a.total_tokens == b.total_tokens
            && a.num_docs == b.num_docs
            && a.num_docs_containing_token(term) == b.num_docs_containing_token(term)
    };
    if !must[..must.len() - 1]
        .iter()
        .all(|leaf| token(leaf) == token(driver) && same_stats(leaf, driver))
    {
        return None;
    }

    let mut layout = reqopt::Layout::new(must.len());
    for (i, leaf) in optional.iter().enumerate() {
        if token(leaf) == token(driver) {
            if !same_stats(leaf, driver) {
                return None;
            }
            layout.push_required();
        } else if let Some(prev) = optional[..i].iter().position(|p| token(p) == token(leaf)) {
            if !same_stats(leaf, &optional[prev]) {
                return None;
            }
            layout.push_repeat(prev);
        } else {
            layout.push_new();
        }
    }
    Some(Eligible {
        layout,
        grouped: false,
    })
}

impl Eligible {
    pub(super) fn partition(self, leaves: &[LoadedLeaf]) -> Option<(Self, usize)> {
        let cost = if self.grouped {
            let [optional, driver] = leaves else {
                return None;
            };
            // Stop-word removal can leave gaps in term indices. Only their
            // order matters for the optional subtotal. The cost guard checks
            // the posting count against the layout to reject missing terms.
            let terms = &optional.postings;
            if terms
                .windows(2)
                .any(|pair| pair[0].term_index() >= pair[1].term_index())
            {
                return None;
            }
            reqopt::eligible_required_cost(
                (0..terms.len().checked_add(1)?).map(|i| {
                    terms
                        .get(i)
                        .map_or(driver.postings.as_slice(), std::slice::from_ref)
                }),
                self.layout,
            )?
        } else {
            reqopt::eligible_required_cost(
                leaves.iter().map(|leaf| leaf.postings.as_slice()),
                self.layout,
            )?
        };
        Some((self, cost))
    }
}

pub(super) fn collect<D: WandDocuments, K: Copy + Ord>(
    documents: &D,
    leaves: Vec<LoadedLeaf>,
    plan: (Eligible, usize),
    metrics: &dyn MetricsCollector,
    collector: &mut TopKCollector<K>,
    map_document: impl FnMut(u64) -> Result<Option<K>>,
) -> Result<CollectionStatus> {
    // Specialize the collector as well as the scoring loop. Each query
    // selects once, before constructing the per-document callback.
    let layout = plan.0.layout;
    if layout.shared() {
        collect_plan::<true, D, K>(documents, leaves, plan, metrics, collector, map_document)
    } else {
        collect_plan::<false, D, K>(documents, leaves, plan, metrics, collector, map_document)
    }
}

fn collect_plan<const SHARED: bool, D: WandDocuments, K: Copy + Ord>(
    documents: &D,
    mut leaves: Vec<LoadedLeaf>,
    (Eligible { layout, .. }, required_cost): (Eligible, usize),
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
    let outcome = reqopt::score::<SHARED, D>(
        layout,
        documents,
        (&mut required.postings[0], required.scorer.as_ref()),
        optional
            .iter_mut()
            .flat_map(|leaf| {
                let scorer = leaf.scorer.as_ref();
                leaf.postings
                    .iter_mut()
                    .map(move |posting| (posting, scorer))
            })
            .enumerate()
            .filter(|(i, _)| layout.is_source(*i))
            .map(|(_, term)| term),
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
