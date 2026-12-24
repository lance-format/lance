// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::Literal;

/// Names of the functions Lance defines. Other functions, such as
/// `st_intersects`, go by the name they are registered under.
pub mod function {
    pub const EQ: &str = "eq";
    pub const LT: &str = "lt";
    pub const LT_EQ: &str = "lt_eq";
    pub const GT: &str = "gt";
    pub const GT_EQ: &str = "gt_eq";
    /// One argument with a row per value.
    pub const IN: &str = "in";
    pub const IS_NULL: &str = "is_null";
    /// Arguments: the query text, then `"and"` or `"or"`.
    pub const BM25: &str = "bm25";
    /// Distances take the query vector, as an array of its elements.
    pub const L2: &str = "l2";
    pub const COSINE: &str = "cosine";
    pub const DOT: &str = "dot";
}

/// Names of the tuning hints Lance passes on.
pub mod hint {
    pub const MIN_PARTITIONS: &str = "min_partitions";
    pub const MAX_PARTITIONS: &str = "max_partitions";
    /// From 0 to 1: how far to search between the two bounds above. Lance
    /// uses 0.5 unless told otherwise.
    pub const SEARCH_EFFORT: &str = "search_effort";
    /// `"fast"`, `"normal"` or `"accurate"`: how carefully to score compressed
    /// vectors.
    pub const APPROX_MODE: &str = "approx_mode";
}

/// Tuning for one search. A hint may change speed or recall, never the meaning
/// of the query, so a plugin ignores the ones it does not know.
pub type Hints = BTreeMap<String, String>;

/// `function(.., indexed column, ..)` with constant arguments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clause {
    pub function: String,
    /// Where the indexed column sits among the function's arguments.
    pub key_arg: usize,
    /// The other arguments, in order.
    pub args: Vec<Literal>,
}

/// A function that an index may be able to help with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorPattern {
    pub function: String,
    pub key_arg: usize,
}

impl OperatorPattern {
    pub fn new(function: impl Into<String>, key_arg: usize) -> Self {
        Self {
            function: function.into(),
            key_arg,
        }
    }

    pub fn matches(&self, clause: &Clause) -> bool {
        self.function == clause.function && self.key_arg == clause.key_arg
    }
}

/// How a filter's rows relate to the rows that match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Guarantee {
    Exact,
    /// Some rows may not match, so Lance evaluates the original predicate again.
    Superset,
}

/// A plan for a filter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPlan {
    /// Positions of the clauses this plan answers. Lance evaluates the rest.
    pub consumed: Vec<usize>,
    pub guarantee: Guarantee,
    /// Handed back to [`IndexSegment::filter`](crate::IndexSegment::filter).
    pub query: Bytes,
}

/// A plan for a top-k search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankPlan {
    /// Whether scores depend on counts over the whole table, in which case
    /// Lance collects them and passes the total to every search.
    pub needs_state: bool,
    /// Handed back to [`IndexSegment::rank`](crate::IndexSegment::rank).
    pub query: Bytes,
}
