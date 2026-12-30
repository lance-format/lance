// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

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

/// How a filter's rows relate to the rows that match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Guarantee {
    Exact,
    /// Some rows may not match, so Lance evaluates the original predicate again.
    /// A plugin can use this to leave out a term of an `AND`.
    Superset,
}

/// A plan for the whole of a filter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPlan {
    pub guarantee: Guarantee,
    /// Handed back to [`IndexSegment::filter`](crate::IndexSegment::filter).
    pub query: Bytes,
}

/// A plan for the whole of a top-k search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankPlan {
    /// Whether scores depend on counts over the whole table, in which case
    /// Lance collects them and passes the total to every search.
    pub needs_state: bool,
    /// Handed back to [`IndexSegment::rank`](crate::IndexSegment::rank).
    pub query: Bytes,
}
