// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use roaring::RoaringBitmap;

use super::{IndexedExpression, ScalarIndexExpr, ScalarIndexSearch};

/// The search a parser answered with, unless its answer combines several.
fn single_search(answer: &IndexedExpression) -> Option<&ScalarIndexSearch> {
    match &answer.scalar_query {
        Some(ScalarIndexExpr::Query(search)) => Some(search),
        _ => None,
    }
}

/// Skip the other parsers if no index could cover more fragments.
fn can_gain_coverage(
    search: &ScalarIndexSearch,
    fragment_bitmaps: &HashMap<String, Arc<RoaringBitmap>>,
) -> bool {
    let Some(covered) = fragment_bitmaps.get(&search.index_name) else {
        return false;
    };
    let count = covered.len();
    search.sargable_query().is_some() && fragment_bitmaps.values().any(|other| other.len() > count)
}

// A scan with an ORDER BY can rely on the chosen index being a B-tree.
// Only trade an exact answer for the same lookup on the same kind of index.
fn same_lookup(first: &ScalarIndexSearch, other: &ScalarIndexSearch) -> bool {
    first.column == other.column
        && first.index_type == other.index_type
        && matches!(
            (first.sargable_query(), other.sargable_query()),
            (Some(left), Some(right)) if left == right
        )
}

/// Prefer an exact answer over one that needs rechecking, then improve coverage
/// among equivalent exact searches. Every switch must retain all covered fragments.
pub(super) fn choose_query(
    fragment_bitmaps: &HashMap<String, Arc<RoaringBitmap>>,
    mut queries: impl Iterator<Item = IndexedExpression>,
    is_null_lookup: bool,
) -> Option<IndexedExpression> {
    let mut first = queries.next()?;
    let Some(ScalarIndexExpr::Query(search)) = &mut first.scalar_query else {
        return Some(first);
    };
    // Keep the remaining parsers lazy when no other index could improve the plan.
    // IS NULL must still check for segments without exact null tracking.
    let has_choice = fragment_bitmaps.len() > 1;
    let check_nulls = is_null_lookup && !search.needs_recheck;
    let can_improve = has_choice
        && (search.needs_recheck
            || (first.refine_expr.is_none() && can_gain_coverage(search, fragment_bitmaps)));
    if !(check_nulls || can_improve) {
        return Some(first);
    }

    // Execution opens every segment of the chosen name. A later index can
    // replace the first only if all its segments answer the whole predicate.
    let later = queries.collect::<Vec<_>>();
    let mut inexact = HashSet::new();
    for answer in &later {
        if let Some(segment) = single_search(answer) {
            if check_nulls && segment.index_name == search.index_name {
                search.needs_recheck |= segment.needs_recheck;
            }
            if segment.needs_recheck || answer.refine_expr.is_some() {
                inexact.insert(segment.index_name.as_str());
            }
        }
    }
    if !has_choice || !(search.needs_recheck || can_improve) {
        return Some(first);
    }
    let Some(mut covered) = fragment_bitmaps.get(&search.index_name) else {
        return Some(first);
    };

    let mut best: &ScalarIndexSearch = search;
    let mut selected = None;
    for (position, answer) in later.iter().enumerate() {
        let Some(candidate) = single_search(answer) else {
            continue;
        };
        if candidate.index_name == best.index_name
            || inexact.contains(candidate.index_name.as_str())
        {
            continue;
        }
        let Some(fragments) = fragment_bitmaps.get(&candidate.index_name) else {
            continue;
        };
        if !best.needs_recheck
            && (fragments.len() <= covered.len() || !same_lookup(best, candidate))
        {
            continue;
        }
        if fragments.is_superset(covered) {
            best = candidate;
            covered = fragments;
            selected = Some(position);
        }
    }
    match selected {
        Some(position) => later.into_iter().nth(position),
        None => Some(first),
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use datafusion_common::ScalarValue;
    use rstest::rstest;

    use super::*;
    use crate::scalar::SargableQuery;

    fn equality(name: &str, kind: &str) -> IndexedExpression {
        IndexedExpression::index_query(
            "x".into(),
            name.into(),
            kind.into(),
            Arc::new(SargableQuery::Equals(ScalarValue::Int64(Some(7)))),
        )
    }

    #[rstest]
    #[case::superset(Some(0..3), "BTree", "later")]
    #[case::equal(Some(0..2), "BTree", "first")]
    #[case::subset(Some(0..1), "BTree", "first")]
    #[case::more_but_missing_a_fragment(Some(1..4), "BTree", "first")]
    #[case::different_kind(Some(0..3), "Bitmap", "first")]
    #[case::unknown(None, "BTree", "first")]
    fn exact_index_coverage(
        #[case] later: Option<Range<u32>>,
        #[case] kind: &str,
        #[case] expected: &str,
    ) {
        let mut coverage = HashMap::from([("first".into(), Arc::new((0..2).collect()))]);
        if let Some(fragments) = later {
            coverage.insert("later".into(), Arc::new(fragments.collect()));
        }
        let mut answers = [equality("first", "BTree"), equality("later", kind)].into_iter();
        let chosen = choose_query(&coverage, answers.by_ref(), false).unwrap();
        assert_eq!(single_search(&chosen).unwrap().index_name, expected);
        if kind == "BTree" && coverage.values().all(|bitmap| bitmap.len() <= 2) {
            // Without a possible gain, the other parsers should stay lazy.
            assert_eq!(answers.len(), 1);
        }
    }

    #[test]
    fn wider_coverage_does_not_justify_a_different_or_partial_answer() {
        let coverage = HashMap::from([
            ("first".into(), Arc::new((0..1).collect())),
            ("later".into(), Arc::new((0..3).collect())),
        ]);
        let different_query = IndexedExpression::index_query(
            "x".into(),
            "later".into(),
            "BTree".into(),
            Arc::new(SargableQuery::IsNull()),
        );
        let mut partial = equality("later", "BTree");
        partial.refine_expr = Some(datafusion_expr::col("y").is_null());

        for later in [
            vec![different_query],
            vec![equality("later", "BTree"), partial],
        ] {
            let answers = std::iter::once(equality("first", "BTree")).chain(later);
            let chosen = choose_query(&coverage, answers, false).unwrap();
            assert_eq!(single_search(&chosen).unwrap().index_name, "first");
        }
    }

    #[test]
    fn exact_index_keeps_improving_across_appends() {
        let mut coverage = HashMap::new();
        for (name, end) in [("first", 1), ("second", 2), ("third", 3)] {
            coverage.insert(name.into(), Arc::new((0..end).collect()));
        }
        let answers = ["first", "second", "third"]
            .into_iter()
            .map(|name| equality(name, "Bitmap"));
        let chosen = choose_query(&coverage, answers, false).unwrap();
        assert_eq!(single_search(&chosen).unwrap().index_name, "third");
    }
}
