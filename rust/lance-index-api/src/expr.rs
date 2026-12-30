// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The language queries are written in when they reach an index.
//!
//! It is deliberately small, and Lance's own rather than an engine's, so that it
//! changes only when this contract does. A later version can add nodes: a plugin
//! declines what it does not recognise, and Lance then offers the parts.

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
    /// One literal with a row per value.
    pub const IN: &str = "in";
    pub const IS_NULL: &str = "is_null";
    /// `(column, text, "and" | "or")`: how well the text matches. NULL for a
    /// row that does not match.
    pub const BM25: &str = "bm25";
    /// The arguments of [`BM25`]: whether the text matches. False, not NULL, for
    /// a row without text.
    pub const MATCHES: &str = "matches";
    /// Distances take the query vector, as an array of its elements.
    pub const L2: &str = "l2";
    pub const COSINE: &str = "cosine";
    pub const DOT: &str = "dot";
}

/// One argument of a [`Call`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Arg {
    /// A column, by its position among the columns the query was offered with.
    /// An index on one column only ever sees 0.
    Column(usize),
    Literal(Literal),
}

/// A function of indexed columns and constants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Call {
    pub function: String,
    pub args: Vec<Arg>,
}

impl Call {
    pub fn new(function: impl Into<String>, args: impl IntoIterator<Item = Arg>) -> Self {
        Self {
            function: function.into(),
            args: args.into_iter().collect(),
        }
    }

    /// The column and the constants of a call shaped `function(column, ..)`.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_array::Int32Array;
    /// use lance_index_api::{Arg, Call, Literal, function};
    ///
    /// let seven = Literal::new(Arc::new(Int32Array::from(vec![7])));
    /// let args = [Arg::Column(0), Arg::Literal(seven.clone())];
    /// let call = Call::new(function::EQ, args.clone());
    /// assert_eq!(call.column_first(), Some((0, vec![&seven])));
    ///
    /// let swapped = Call::new(function::EQ, args.into_iter().rev());
    /// assert_eq!(swapped.column_first(), None);
    /// ```
    pub fn column_first(&self) -> Option<(usize, Vec<&Literal>)> {
        let (Arg::Column(column), rest) = self.args.split_first()? else {
            return None;
        };
        let literals = rest.iter().map(|arg| match arg {
            Arg::Literal(literal) => Some(literal),
            Arg::Column(_) => None,
        });
        Some((*column, literals.collect::<Option<_>>()?))
    }
}

/// Which rows a query wants, with SQL's rules for NULL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Predicate {
    Call(Call),
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
}

impl Predicate {
    /// Whether `accept` holds for every call.
    pub fn all_calls(&self, accept: &mut dyn FnMut(&Call) -> bool) -> bool {
        match self {
            Self::Call(call) => accept(call),
            Self::And(terms) | Self::Or(terms) => terms.iter().all(|term| term.all_calls(accept)),
            Self::Not(term) => term.all_calls(accept),
        }
    }
}

/// What a query ranks rows by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Score {
    Call(Call),
    /// Ignores NULLs, as SQL's `sum` does. NULL if every term is.
    Sum(Vec<Self>),
    /// Ignores NULLs, as SQL's `max` does. NULL if every term is.
    Max(Vec<Self>),
    Scale(Box<Self>, f32),
}

impl Score {
    /// Whether `accept` holds for every call.
    pub fn all_calls(&self, accept: &mut dyn FnMut(&Call) -> bool) -> bool {
        match self {
            Self::Call(call) => accept(call),
            Self::Sum(terms) | Self::Max(terms) => terms.iter().all(|term| term.all_calls(accept)),
            Self::Scale(term, _) => term.all_calls(accept),
        }
    }
}

/// The best rows by `score`, among those that `filter` selects.
///
/// Rows with a NULL score are left out. A text search for "`a` in the title,
/// not `b` in the body, ideally `c` in the body" is:
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::StringArray;
/// use lance_index_api::{Arg, Call, Literal, Predicate, RankQuery, Score, function};
///
/// const TITLE: usize = 0;
/// const BODY: usize = 1;
/// let args = |column, text: &str| {
///     let literal = |text: &str| Arg::Literal(Literal::new(Arc::new(StringArray::from(vec![text]))));
///     [Arg::Column(column), literal(text), literal("or")]
/// };
/// let bm25 = |column, text| Score::Call(Call::new(function::BM25, args(column, text)));
/// let matches = |column, text| Predicate::Call(Call::new(function::MATCHES, args(column, text)));
///
/// let query = RankQuery {
///     score: Score::Sum(vec![bm25(TITLE, "a"), bm25(BODY, "c")]),
///     highest_first: true,
///     filter: Some(Predicate::And(vec![
///         matches(TITLE, "a"),
///         Predicate::Not(Box::new(matches(BODY, "b"))),
///     ])),
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankQuery {
    pub score: Score,
    /// True for relevance, false for a distance.
    pub highest_first: bool,
    /// Only what the index itself can check. Lance passes any other filter as a
    /// [`RowMask`](crate::RowMask).
    pub filter: Option<Predicate>,
}

impl RankQuery {
    /// Whether `accept` holds for every call.
    pub fn all_calls(&self, accept: &mut dyn FnMut(&Call) -> bool) -> bool {
        self.score.all_calls(accept)
            && self
                .filter
                .as_ref()
                .is_none_or(|filter| filter.all_calls(accept))
    }
}
