// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Three-valued-logic (3VL) page matching for [`BTreeIndex`].

use std::collections::HashSet;
use std::ops::Bound;

use arrow_schema::DataType;
use datafusion_common::ScalarValue;
use lance_core::{Error, Result};

use super::{
    BTreeIndex, Matches, OrderableScalarValue, PageQuery, compute_next_prefix, dedup_matches,
    wrap_bound,
};
use crate::scalar::{SargableQuery, SearchOptions};

impl BTreeIndex {
    pub(super) fn matching_pages(
        &self,
        query: &SargableQuery,
        options: SearchOptions,
    ) -> Result<Vec<Matches>> {
        let track_nulls = options.track_nulls();
        let bound_is_null = |b: &Bound<ScalarValue>| matches!(b, Bound::Included(v) | Bound::Excluded(v) if v.is_null());

        // `Range(Unbounded, Unbounded)` compiles to literal `TRUE` for EVERY row
        // (including NULLs) in both tracking modes.
        if matches!(
            query,
            SargableQuery::Range(Bound::Unbounded, Bound::Unbounded)
        ) {
            return Ok(self
                .page_lookup
                .all_page_ids()?
                .into_iter()
                .map(Matches::All)
                .collect());
        }

        // An empty IN list is unconditionally FALSE for EVERY row, even NULLs.
        if let SargableQuery::IsIn(values) = query
            && values.is_empty()
        {
            return Ok(Vec::new());
        }

        let all_pages_unknown = || -> Result<Vec<Matches>> {
            if track_nulls {
                Ok(self
                    .page_lookup
                    .all_page_ids()?
                    .into_iter()
                    .map(Matches::AllUnknown)
                    .collect())
            } else {
                Ok(Vec::new())
            }
        };

        let mut pages = match query {
            SargableQuery::Equals(val) if val.is_null() => return all_pages_unknown(),
            SargableQuery::Equals(val) => self
                .page_lookup
                .pages_eq(&OrderableScalarValue(val.clone()))?,
            SargableQuery::Range(start, end) if bound_is_null(start) || bound_is_null(end) => {
                if !track_nulls {
                    return Ok(Vec::new());
                }
                let lo_null = bound_is_null(start);
                let hi_null = bound_is_null(end);
                let both_unknown = (lo_null && hi_null)
                    || (lo_null && matches!(end, Bound::Unbounded))
                    || (hi_null && matches!(start, Bound::Unbounded));
                if both_unknown {
                    return all_pages_unknown();
                }
                // One bound is non-null and the other is NULL: rows failing the
                // non-null bound are FALSE (FALSE AND UNKNOWN = FALSE), while
                // rows satisfying it or with NULL key are UNKNOWN.
                let is_plain_float = is_plain_float_type(&self.data_type);
                let float_zero_sensitive =
                    is_plain_float && (is_float_zero_bound(start) || is_float_zero_bound(end));
                let eff_start = if lo_null {
                    Bound::Unbounded
                } else if is_plain_float {
                    normalize_lower_float_zero(start)
                } else {
                    normalize_plain_float_zero_bound_to_pos(start)
                };
                let eff_end = if hi_null {
                    Bound::Unbounded
                } else if is_plain_float {
                    normalize_upper_float_zero(end)
                } else {
                    normalize_plain_float_zero_bound_to_pos(end)
                };
                let mut range_pages: Vec<Matches> = self
                    .page_lookup
                    .pages_between((eff_start.as_ref(), eff_end.as_ref()))?
                    .into_iter()
                    .map(|m| match m {
                        Matches::All(pid)
                            if !float_zero_sensitive && self.page_lookup.page_has_no_nulls(pid) =>
                        {
                            Matches::AllUnknown(pid)
                        }
                        Matches::All(pid) | Matches::Some(pid) => Matches::Some(pid),
                        Matches::AllUnknown(pid) => Matches::AllUnknown(pid),
                    })
                    .collect();
                for &pid in &self.page_lookup.all_null_pages {
                    range_pages.push(Matches::AllUnknown(pid));
                }
                for &pid in &self.page_lookup.null_pages {
                    range_pages.push(Matches::Some(pid));
                }
                dedup_matches(&mut range_pages);
                return Ok(range_pages);
            }
            SargableQuery::Range(start, end) => {
                if is_plain_float_type(&self.data_type) {
                    let eff_start = normalize_lower_float_zero(start);
                    let eff_end = normalize_upper_float_zero(end);
                    self.page_lookup
                        .pages_between((eff_start.as_ref(), eff_end.as_ref()))?
                } else {
                    let eff_start = normalize_plain_float_zero_bound_to_pos(start);
                    let eff_end = normalize_plain_float_zero_bound_to_pos(end);
                    self.page_lookup
                        .pages_between((eff_start.as_ref(), eff_end.as_ref()))?
                }
            }
            SargableQuery::IsIn(values) if values.logical_null_count() > 0 => {
                if !track_nulls {
                    self.page_lookup
                        .candidate_matches_for_values(values.as_ref())?
                } else if !self.page_lookup.is_directory_ordered {
                    // Conservative: unordered/overlapping directory cannot prove
                    // page exclusion, so evaluate every non-all-null page as Some
                    // and mark only proven all-null pages as AllUnknown.
                    let mut out: Vec<Matches> = self
                        .page_lookup
                        .non_all_null_page_ids()?
                        .into_iter()
                        .map(Matches::Some)
                        .collect();
                    out.extend(
                        self.page_lookup
                            .all_null_pages
                            .iter()
                            .copied()
                            .map(Matches::AllUnknown),
                    );
                    dedup_matches(&mut out);
                    return Ok(out);
                } else {
                    let mut out: Vec<Matches> = self
                        .page_lookup
                        .candidate_matches_for_values(values.as_ref())?
                        .into_iter()
                        .map(|m| match m {
                            Matches::All(pid) if !self.page_lookup.page_has_no_nulls(pid) => {
                                Matches::Some(pid)
                            }
                            other => other,
                        })
                        .collect();
                    let candidate_ids: HashSet<u32> = out.iter().map(|m| m.page_id()).collect();
                    for pid in self.page_lookup.all_page_ids()? {
                        if !candidate_ids.contains(&pid) {
                            out.push(Matches::AllUnknown(pid));
                        }
                    }
                    dedup_matches(&mut out);
                    return Ok(out);
                }
            }
            SargableQuery::IsIn(values) => self.page_lookup.pages_in(values.as_ref())?,
            SargableQuery::FullTextSearch(_) => {
                return Err(Error::invalid_input(
                    "full text search is not supported for BTree index, build a inverted index for it",
                ));
            }
            SargableQuery::IsNull() => return Ok(self.page_lookup.pages_null()),
            SargableQuery::LikePrefix(prefix) if prefix.is_null() => return all_pages_unknown(),
            SargableQuery::LikePrefix(prefix) => {
                // Normalize supported string literals (Utf8/LargeUtf8/Utf8View) to
                // the column's string type for [prefix, next_prefix) range pruning.
                let normalized = match (prefix, &self.data_type) {
                    (
                        ScalarValue::Utf8(Some(s))
                        | ScalarValue::LargeUtf8(Some(s))
                        | ScalarValue::Utf8View(Some(s)),
                        DataType::Utf8,
                    ) => Some((
                        ScalarValue::Utf8(Some(s.clone())),
                        compute_next_prefix(s).map(|n| ScalarValue::Utf8(Some(n))),
                    )),
                    (
                        ScalarValue::Utf8(Some(s))
                        | ScalarValue::LargeUtf8(Some(s))
                        | ScalarValue::Utf8View(Some(s)),
                        DataType::LargeUtf8,
                    ) => Some((
                        ScalarValue::LargeUtf8(Some(s.clone())),
                        compute_next_prefix(s).map(|n| ScalarValue::LargeUtf8(Some(n))),
                    )),
                    (
                        ScalarValue::Utf8(Some(s))
                        | ScalarValue::LargeUtf8(Some(s))
                        | ScalarValue::Utf8View(Some(s)),
                        DataType::Utf8View,
                    ) => Some((
                        ScalarValue::Utf8View(Some(s.clone())),
                        compute_next_prefix(s).map(|n| ScalarValue::Utf8View(Some(n))),
                    )),
                    (
                        ScalarValue::Utf8(Some(s))
                        | ScalarValue::LargeUtf8(Some(s))
                        | ScalarValue::Utf8View(Some(s)),
                        DataType::Dictionary(_, val_ty),
                    ) if matches!(
                        val_ty.as_ref(),
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    ) =>
                    {
                        let mk = |v: String| match val_ty.as_ref() {
                            DataType::LargeUtf8 => ScalarValue::LargeUtf8(Some(v)),
                            DataType::Utf8View => ScalarValue::Utf8View(Some(v)),
                            _ => ScalarValue::Utf8(Some(v)),
                        };
                        Some((mk(s.clone()), compute_next_prefix(s).map(mk)))
                    }
                    _ => None,
                };
                if let Some((start_val, end_val)) = normalized {
                    let start = Bound::Included(OrderableScalarValue(start_val));
                    let end = match end_val {
                        Some(next) => Bound::Excluded(OrderableScalarValue(next)),
                        None => Bound::Unbounded,
                    };
                    self.page_lookup
                        .pages_between((start.as_ref(), end.as_ref()))?
                } else {
                    // Conservative fallback: evaluate every non-all-null page as
                    // `Matches::Some` (never `Matches::All`!) so FlatIndex applies
                    // the predicate rather than falsely accepting non-matching pages.
                    self.page_lookup
                        .non_all_null_page_ids()?
                        .into_iter()
                        .map(Matches::Some)
                        .collect()
                }
            }
        };

        // Demote any `Matches::All` on a null-bearing page (e.g. legacy mixed page
        // whose recorded `min` is non-NULL despite `null_count > 0`) to `Matches::Some`
        // so NULL rows are never reported as TRUE.
        for m in &mut pages {
            if let Matches::All(pid) = *m
                && !self.page_lookup.page_has_no_nulls(pid)
            {
                *m = Matches::Some(pid);
            }
        }

        // For non-IsNull queries, also include null pages so that null row IDs
        // are tracked in the result. Any comparison with NULL yields NULL, and
        // we need this information for correct three-valued logic (e.g. NOT,
        // OR). Without this, a query like `NOT(x = 0)` on data where 0 doesn't
        // exist would incorrectly include NULL rows.
        if track_nulls && self.page_lookup.has_any_nulls() {
            let existing: HashSet<u32> = pages.iter().map(|m| m.page_id()).collect();
            for &page_id in &self.page_lookup.null_pages {
                if !existing.contains(&page_id) {
                    pages.push(Matches::Some(page_id));
                }
            }
            for &page_id in &self.page_lookup.all_null_pages {
                if !existing.contains(&page_id) {
                    pages.push(Matches::AllUnknown(page_id));
                }
            }
        }

        Ok(pages)
    }
}

// DataFusion's `normalize_float_zero` and Lance's `signed_zero` rewrite apply
// strictly to plain `Float16/32/64` columns (not `Dictionary(_, Float*)`).
// Match that exact boundary so directory pruning, `FlatIndex`, `search_ordered`,
// and `ordered_index_scan` agree on every row.
pub(super) fn is_plain_float_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Float16 | DataType::Float32 | DataType::Float64
    )
}

fn is_float_zero_scalar(s: &ScalarValue) -> bool {
    match s {
        ScalarValue::Float16(Some(v)) => v.to_f32() == 0.0,
        ScalarValue::Float32(Some(v)) => *v == 0.0,
        ScalarValue::Float64(Some(v)) => *v == 0.0,
        _ => false,
    }
}

fn is_float_zero_bound(b: &Bound<ScalarValue>) -> bool {
    match b {
        Bound::Included(s) | Bound::Excluded(s) => is_float_zero_scalar(s),
        Bound::Unbounded => false,
    }
}

fn replace_float_zero_sign(s: &ScalarValue, neg_zero: bool) -> ScalarValue {
    match s {
        ScalarValue::Float16(Some(v)) if v.to_f32() == 0.0 => {
            ScalarValue::Float16(Some(if neg_zero {
                half::f16::NEG_ZERO
            } else {
                half::f16::ZERO
            }))
        }
        ScalarValue::Float32(Some(v)) if *v == 0.0 => {
            ScalarValue::Float32(Some(if neg_zero { -0.0 } else { 0.0 }))
        }
        ScalarValue::Float64(Some(v)) if *v == 0.0 => {
            ScalarValue::Float64(Some(if neg_zero { -0.0 } else { 0.0 }))
        }
        other => other.clone(),
    }
}

// Arrow total-order sorts `-0.0 < +0.0` whereas SQL/DataFusion float comparisons
// treat `-0.0 == +0.0`. Normalize signed-zero range endpoints into total-order bounds
// so directory pruning neither drops `-0.0` pages nor over-matches `[+0.0]` pages.
pub(super) fn normalize_lower_float_zero_scalar(bound: &Bound<ScalarValue>) -> Bound<ScalarValue> {
    match bound {
        Bound::Included(s) if is_float_zero_scalar(s) => {
            Bound::Included(replace_float_zero_sign(s, true))
        }
        Bound::Excluded(s) if is_float_zero_scalar(s) => {
            Bound::Excluded(replace_float_zero_sign(s, false))
        }
        other => other.clone(),
    }
}

pub(super) fn normalize_upper_float_zero_scalar(bound: &Bound<ScalarValue>) -> Bound<ScalarValue> {
    match bound {
        Bound::Included(s) if is_float_zero_scalar(s) => {
            Bound::Included(replace_float_zero_sign(s, false))
        }
        Bound::Excluded(s) if is_float_zero_scalar(s) => {
            Bound::Excluded(replace_float_zero_sign(s, true))
        }
        other => other.clone(),
    }
}

fn normalize_lower_float_zero(bound: &Bound<ScalarValue>) -> Bound<OrderableScalarValue> {
    wrap_bound(&normalize_lower_float_zero_scalar(bound))
}

fn normalize_upper_float_zero(bound: &Bound<ScalarValue>) -> Bound<OrderableScalarValue> {
    wrap_bound(&normalize_upper_float_zero_scalar(bound))
}

// DataFusion normalizes each comparison operand independently by its own type:
// plain `Float16/32/64` scalar bounds normalize `-0.0 -> +0.0`, while
// `ScalarValue::Dictionary` bounds preserve their original sign.
fn normalize_plain_float_zero_bound_to_pos(
    bound: &Bound<ScalarValue>,
) -> Bound<OrderableScalarValue> {
    let norm = |s: &ScalarValue| {
        if is_float_zero_scalar(s) {
            replace_float_zero_sign(s, false)
        } else {
            s.clone()
        }
    };
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(s) => Bound::Included(OrderableScalarValue(norm(s))),
        Bound::Excluded(s) => Bound::Excluded(OrderableScalarValue(norm(s))),
    }
}
