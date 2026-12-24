// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The counts that `bm25` scores depend on.
//!
//! These cross the contract in both directions, so their encoding is part of
//! it: every segment reports its own, Lance adds the rows outside the index,
//! and every search receives the total.

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Counts over some of the rows, for the terms of one query.
///
/// ```
/// use lance_index_api::bm25::Statistics;
///
/// let segment = Statistics {
///     documents: 2,
///     total_terms: 9,
///     documents_with_term: [("lance".to_string(), 1)].into(),
/// };
/// let mut total = segment.clone();
/// total.merge(&Statistics::decode(&segment.encode().unwrap()).unwrap());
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

    pub fn encode(&self) -> Result<Bytes> {
        Ok(serde_json::to_vec(self)?.into())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes)
            .map_err(|error| Error::Corrupt(format!("bm25 statistics: {error}")))
    }
}
