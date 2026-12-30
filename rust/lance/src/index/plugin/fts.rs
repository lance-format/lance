// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Writes full text queries in the language plugins read.

use std::sync::Arc;

use arrow_array::StringArray;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery, Operator};
use lance_index_api::{Arg, Call, Literal, Predicate, RankQuery, Score, bm25, function};

/// `query` as one ranked search over `columns`, or `None` if the language has
/// no way to say it: phrases, terms expanded against the dictionary, and scores
/// that depend on a nested requirement.
pub fn rank_query(query: &FtsQuery, columns: &[&str]) -> Option<RankQuery> {
    let (mut scores, mut filter) = clauses(query, columns)?;
    let score = if scores.len() == 1 {
        scores.remove(0)
    } else {
        Score::Sum(scores)
    };
    let filter = match filter.len() {
        0 => None,
        1 => Some(filter.remove(0)),
        _ => Some(Predicate::And(filter)),
    };
    Some(RankQuery {
        score,
        highest_first: true,
        filter,
    })
}

/// The scores to add up, and the predicates that must all hold.
fn clauses(query: &FtsQuery, columns: &[&str]) -> Option<(Vec<Score>, Vec<Predicate>)> {
    match query {
        FtsQuery::Boolean(query) => {
            let scores = |queries: &[FtsQuery]| {
                let queries = queries.iter().map(|query| score(query, columns));
                queries.collect::<Option<Vec<_>>>()
            };
            let mut all = scores(&query.must)?;
            let mut filter = all.iter().map(bm25::matches).collect::<Option<Vec<_>>>()?;
            for prohibited in scores(&query.must_not)? {
                filter.push(Predicate::Not(Box::new(bm25::matches(&prohibited)?)));
            }
            all.extend(scores(&query.should)?);
            (!all.is_empty()).then_some((all, filter))
        }
        FtsQuery::Boost(query) => {
            let (mut scores, mut filter) = clauses(&query.positive, columns)?;
            if !filter.iter().any(|term| !matches!(term, Predicate::Not(_))) {
                // Without this the negative side alone would select a row.
                filter.push(match scores.as_slice() {
                    [score] => bm25::matches(score)?,
                    _ => return None,
                });
            }
            let negative = score(&query.negative, columns)?;
            scores.push(Score::Scale(Box::new(negative), -query.negative_boost));
            Some((scores, filter))
        }
        query => Some((vec![score(query, columns)?], Vec::new())),
    }
}

/// `query` as a score alone, which it can be if it requires nothing.
fn score(query: &FtsQuery, columns: &[&str]) -> Option<Score> {
    match query {
        FtsQuery::Match(query) => match_score(query, columns),
        FtsQuery::MultiMatch(query) => {
            let queries = query.match_queries.iter();
            let scores = queries.map(|query| match_score(query, columns));
            Some(Score::Max(scores.collect::<Option<_>>()?))
        }
        FtsQuery::Boolean(query)
            if query.must.is_empty() && query.must_not.is_empty() && !query.should.is_empty() =>
        {
            let scores = query.should.iter().map(|query| score(query, columns));
            Some(Score::Sum(scores.collect::<Option<_>>()?))
        }
        _ => None,
    }
}

fn match_score(query: &MatchQuery, columns: &[&str]) -> Option<Score> {
    let list_element = query
        .document_granularity
        .is_some_and(|granularity| granularity.is_list_element());
    if query.expands_vocabulary() || list_element {
        return None;
    }
    let name = query.column.as_deref()?;
    let column = columns.iter().position(|column| *column == name)?;
    let score = Score::Call(bm25_call(column, &query.terms, query.operator));
    Some(if query.boost == 1.0 {
        score
    } else {
        Score::Scale(Box::new(score), query.boost)
    })
}

fn bm25_call(column: usize, terms: &str, operator: Operator) -> Call {
    let operator = match operator {
        Operator::And => "and",
        Operator::Or => "or",
    };
    let text = |value: &str| {
        let value = StringArray::from(vec![value.to_string()]);
        Arg::Literal(Literal::new(Arc::new(value)))
    };
    Call::new(
        function::BM25,
        [Arg::Column(column), text(terms), text(operator)],
    )
}
