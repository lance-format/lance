// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The counts that `bm25` scores depend on.
//!
//! These cross the contract in both directions, so their encoding is part of
//! it: every search reports its own, Lance adds the rows outside the index, and
//! every search receives the total. There is one entry for each column of the
//! query, in order.

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::{Call, Error, Predicate, Result, Score, function};

/// Counts over some of the rows of one column, for the terms of one query.
///
/// ```
/// use lance_index_api::bm25::{self, Statistics};
///
/// let segment = Statistics {
///     documents: 2,
///     total_terms: 9,
///     documents_with_term: [("lance".to_string(), 1)].into(),
/// };
/// let mut total = segment.clone();
/// let received = bm25::decode(&bm25::encode(&[segment]).unwrap()).unwrap();
/// total.merge(&received[0]);
/// assert_eq!(total.documents, 4);
/// assert_eq!(total.documents_with_term["lance"], 2);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Statistics {
    pub documents: u64,
    pub total_terms: u64,
    /// Every term of the query, including those that no document has. Lance only
    /// counts these terms in the rows it adds.
    pub documents_with_term: BTreeMap<String, u64>,
}

impl Statistics {
    /// Add the counts of a disjoint set of rows.
    pub fn merge(&mut self, other: &Self) {
        self.documents += other.documents;
        self.total_terms += other.total_terms;
        for (term, documents) in &other.documents_with_term {
            *self.documents_with_term.entry(term.clone()).or_default() += documents;
        }
    }
}

pub fn encode(columns: &[Statistics]) -> Result<Bytes> {
    Ok(serde_json::to_vec(columns)?.into())
}

pub fn decode(bytes: &[u8]) -> Result<Vec<Statistics>> {
    serde_json::from_slice(bytes)
        .map_err(|error| Error::Corrupt(format!("bm25 statistics: {error}")))
}

/// The filter that selects the rows with a score, which is how a text search
/// requires a clause. `None` if anything but `bm25` contributes.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::StringArray;
/// use lance_index_api::{Arg, Call, Literal, Predicate, Score, bm25, function};
///
/// let literal = |text: &str| Arg::Literal(Literal::new(Arc::new(StringArray::from(vec![text]))));
/// let args = [Arg::Column(0), literal("lance"), literal("or")];
/// let score = Score::Call(Call::new(function::BM25, args.clone()));
///
/// let matches = Predicate::Call(Call::new(function::MATCHES, args));
/// assert_eq!(bm25::matches(&score), Some(matches.clone()));
/// assert_eq!(bm25::matches(&Score::Scale(Box::new(score), 2.0)), Some(matches));
/// ```
pub fn matches(score: &Score) -> Option<Predicate> {
    Some(match score {
        Score::Call(call) if call.function == function::BM25 => {
            Predicate::Call(Call::new(function::MATCHES, call.args.clone()))
        }
        Score::Call(_) => return None,
        Score::Sum(terms) | Score::Max(terms) => {
            Predicate::Or(terms.iter().map(matches).collect::<Option<_>>()?)
        }
        Score::Scale(term, _) => return matches(term),
    })
}
