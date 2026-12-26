// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;

use itertools::{EitherOrBoth, Itertools};
use lance_core::deepsize::DeepSizeOf;
use roaring::RoaringBitmap;

use super::RowAddrSelection::{Full, Partial};
use super::{RowAddrMask, RowAddrSelection, RowAddrTreeMap, RowSetOps};

/// A set of row ids, with optional set of nulls.
///
/// This is often a result of a filter, where `selected` represents the rows that
/// passed the filter, and `nulls` represents the rows where the filter evaluated
/// to null. For example, in SQL `NULL > 5` evaluates to null. This is distinct
/// from being deselected to support proper three-valued logic for NOT.
/// (`NOT FALSE` is TRUE, `NOT TRUE` is FALSE, but `NOT NULL` is NULL.
/// `NULL | TRUE = TRUE`, `NULL & FALSE = FALSE`, but `NULL | FALSE = NULL`
/// and `NULL & TRUE = NULL`).
#[derive(Clone, Debug, Default, DeepSizeOf)]
pub struct NullableRowAddrSet {
    selected: RowAddrTreeMap,
    // Rows that are NULL. These rows are considered NULL even if they are also in `selected`.
    nulls: RowAddrTreeMap,
}

impl NullableRowAddrSet {
    /// Create a new RowSelection from selected rows and null rows.
    ///
    /// `nulls` may have overlap with `selected`. Rows in `nulls` are considered NULL,
    /// even if they are also in `selected`.
    pub fn new(selected: RowAddrTreeMap, nulls: RowAddrTreeMap) -> Self {
        Self { selected, nulls }
    }

    pub fn with_nulls(mut self, nulls: RowAddrTreeMap) -> Self {
        self.nulls = nulls;
        self
    }

    /// Create an empty selection. Alias for [Default::default]
    pub fn empty() -> Self {
        Default::default()
    }

    /// Get the number of TRUE rows (selected but not null).
    ///
    /// Returns None if the number of TRUE rows cannot be determined. This happens
    /// if the underlying RowAddrTreeMap has full fragments selected.
    pub fn len(&self) -> Option<u64> {
        self.true_rows().len()
    }

    pub fn is_empty(&self) -> bool {
        self.selected.is_empty()
    }

    /// Check if a row_id is selected (TRUE)
    pub fn selected(&self, row_id: u64) -> bool {
        self.selected.contains(row_id) && !self.nulls.contains(row_id)
    }

    /// Get the null rows
    pub fn null_rows(&self) -> &RowAddrTreeMap {
        &self.nulls
    }

    /// Get the raw `selected` bitmap.
    ///
    /// This is the backing field, **not** a semantic "TRUE ∪ NULL" set: a NULL
    /// row may be stored only in `nulls` without appearing in `selected`. Use
    /// this when you want a zero-copy view of the raw representation (e.g.
    /// wire serialization that sends `selected` and `nulls` as separate sets).
    /// For "TRUE rows only", use [`Self::true_rows`].
    pub fn selected_rows(&self) -> &RowAddrTreeMap {
        &self.selected
    }

    /// Get the TRUE rows (selected but not null)
    pub fn true_rows(&self) -> RowAddrTreeMap {
        self.selected.clone() - &self.nulls
    }

    /// Consume the selection and return its raw selected and null sets without copying.
    ///
    /// ```
    /// use lance_select::{NullableRowAddrSet, RowAddrTreeMap};
    /// let set = NullableRowAddrSet::new(RowAddrTreeMap::new(), RowAddrTreeMap::new());
    /// let (selected, nulls) = set.into_parts();
    /// assert_eq!(selected, RowAddrTreeMap::new());
    /// assert_eq!(nulls, RowAddrTreeMap::new());
    /// ```
    pub fn into_parts(self) -> (RowAddrTreeMap, RowAddrTreeMap) {
        (self.selected, self.nulls)
    }

    pub fn union_all(selections: &[Self]) -> Self {
        let selected = RowAddrTreeMap::union_all(
            &selections
                .iter()
                .map(|s| &s.selected)
                .collect::<Vec<&RowAddrTreeMap>>(),
        );
        let nulls = RowAddrTreeMap::union_all(
            &selections
                .iter()
                .map(|s| &s.nulls)
                .collect::<Vec<&RowAddrTreeMap>>(),
        );
        // TRUE | NULL = TRUE, so remove any TRUE rows from nulls.
        // A row is TRUE in some input iff it's in that input's (selected - nulls).
        let any_true = selections
            .iter()
            .map(|s| s.selected.clone() - &s.nulls)
            .fold(RowAddrTreeMap::new(), |acc, t| acc | t);
        let nulls = nulls - &any_true;
        Self { selected, nulls }
    }
}

impl PartialEq for NullableRowAddrSet {
    fn eq(&self, other: &Self) -> bool {
        // Semantic equality: two sets are equal iff they decode to the same
        // Kleene state on every row. Comparing raw `selected` would be wrong
        // because a NULL row can be represented either inside or outside the
        // `selected` bitmap.
        if !maps_equal_except_nulls(&self.nulls, &other.nulls, None) {
            return false;
        }
        maps_equal_except_nulls(&self.selected, &other.selected, Some(&self.nulls))
    }
}

fn maps_equal_except_nulls(
    left: &RowAddrTreeMap,
    right: &RowAddrTreeMap,
    nulls: Option<&RowAddrTreeMap>,
) -> bool {
    let mut pairs = left
        .iter()
        .merge_join_by(right.iter(), |(left, _), (right, _)| left.cmp(right))
        .map(|entry| {
            let (fragment, left, right) = match entry {
                EitherOrBoth::Both((fragment, left), (_, right)) => {
                    (fragment, Some(left), Some(right))
                }
                EitherOrBoth::Left((fragment, left)) => (fragment, Some(left), None),
                EitherOrBoth::Right((fragment, right)) => (fragment, None, Some(right)),
            };
            (left, right, nulls.and_then(|nulls| nulls.get(fragment)))
        });

    // Many unequal masks differ in the first fragment, where Roaring's
    // own comparison can exit before inspecting the remaining containers.
    let Some((first_left, first_right, first_nulls)) = pairs.next() else {
        return true;
    };
    if !selections_equal_except_nulls(first_left, first_right, first_nulls, RoaringBitmap::eq) {
        return false;
    }
    // Avoid probing each sparse fragment. Only try the word-wise comparator
    // where the first matched selection suggests a large dense mask.
    let dense = left.inner.len() > 1
        && right.inner.len() > 1
        && matches!(first_left, Some(Partial(bitmap)) if bitmap_has_only_bitsets(bitmap));
    if dense {
        pairs.all(|(left, right, nulls)| {
            selections_equal_except_nulls(left, right, nulls, bitmaps_equal)
        })
    } else {
        pairs.all(|(left, right, nulls)| {
            selections_equal_except_nulls(left, right, nulls, RoaringBitmap::eq)
        })
    }
}

fn selections_equal_except_nulls(
    left: Option<&RowAddrSelection>,
    right: Option<&RowAddrSelection>,
    nulls: Option<&RowAddrSelection>,
    bitmap_eq: impl FnOnce(&RoaringBitmap, &RoaringBitmap) -> bool,
) -> bool {
    if matches!(nulls, Some(Full)) {
        return true;
    }
    let nulls = match nulls {
        Some(Partial(nulls)) => Some(nulls),
        _ => None,
    };
    match (left, right) {
        (Some(Full), Some(Full)) | (None, None) => true,
        (Some(Partial(left)), Some(Partial(right))) => {
            if let Some(nulls) = nulls {
                let left_len = left.len();
                let right_len = right.len();
                if nulls.is_empty() {
                    return left_len == right_len && left.intersection_len(right) == left_len;
                }
                if left_len == right_len && left.intersection_len(right) == left_len {
                    return true;
                }
                // Comparing non-null cardinalities uses u64 subtraction that cannot
                // underflow (intersection_len <= len) and avoids XOR allocation when
                // one bitmap is a subset of the other or cardinalities differ.
                if left_len - left.intersection_len(nulls)
                    != right_len - right.intersection_len(nulls)
                {
                    return false;
                }
                if left_len != right_len && left.intersection_len(right) == left_len.min(right_len)
                {
                    return true;
                }
                // Only differences outside NULL rows matter. Limit scratch space
                // to one fragment instead of cloning both complete TRUE sets.
                (left ^ right).is_subset(nulls)
            } else {
                bitmap_eq(left, right)
            }
        }
        (Some(Partial(rows)), None) | (None, Some(Partial(rows))) => {
            nulls.map_or_else(|| rows.is_empty(), |nulls| rows.is_subset(nulls))
        }
        (Some(Full), Some(Partial(rows))) | (Some(Partial(rows)), Some(Full)) => {
            // Full fragments need no bitmap expansion: rows OR nulls must
            // cover the entire u32 offset domain.
            nulls.map_or_else(
                || rows.is_full(),
                |nulls| rows.union_len(nulls) == u64::from(u32::MAX) + 1,
            )
        }
        (Some(Full), None) | (None, Some(Full)) => nulls.is_some_and(|nulls| nulls.is_full()),
    }
}

fn bitmap_has_only_bitsets(bitmap: &RoaringBitmap) -> bool {
    if bitmap.is_full() {
        return false;
    }
    let stats = bitmap.statistics();
    stats.n_bitset_containers != 0 && stats.n_bitset_containers == stats.n_containers
}

fn bitmaps_equal(left: &RoaringBitmap, right: &RoaringBitmap) -> bool {
    // Roaring 0.11.5's statistics can overflow the run cardinality counter
    // for a full u32 domain. Its normal equality handles these bitmaps.
    if left.is_full() || right.is_full() {
        return left == right;
    }
    let left_stats = left.statistics();
    if left_stats.n_bitset_containers == 0
        || left_stats.n_bitset_containers != left_stats.n_containers
    {
        return left == right;
    }
    let right_stats = right.statistics();
    if right_stats.n_bitset_containers != right_stats.n_containers {
        return left == right;
    }

    // Equal cardinalities and containment imply equality. On 0.11.5,
    // bitset containment compares words instead of visiting every set bit.
    left_stats.cardinality == right_stats.cardinality && left.is_subset(right)
}

impl std::ops::BitAndAssign<&Self> for NullableRowAddrSet {
    fn bitand_assign(&mut self, rhs: &Self) {
        self.nulls = if self.nulls.is_empty() && rhs.nulls.is_empty() {
            RowAddrTreeMap::new() // Fast path
        } else {
            (self.nulls.clone() & &rhs.nulls) // null and null -> null
            | (self.nulls.clone() & &rhs.selected) // null and true -> null
            | (rhs.nulls.clone() & &self.selected) // true and null -> null
        };

        self.selected &= &rhs.selected;
    }
}

impl std::ops::BitOrAssign<&Self> for NullableRowAddrSet {
    fn bitor_assign(&mut self, rhs: &Self) {
        self.nulls = if self.nulls.is_empty() && rhs.nulls.is_empty() {
            RowAddrTreeMap::new() // Fast path
        } else {
            // null or null -> null (excluding rows that are true in either)
            let true_rows =
                (self.selected.clone() - &self.nulls) | (rhs.selected.clone() - &rhs.nulls);
            (self.nulls.clone() | &rhs.nulls) - true_rows
        };

        self.selected |= &rhs.selected;
    }
}

/// A version of [`RowAddrMask`] that supports nulls.
///
/// This mask handles three-valued logic for SQL expressions, where a filter can
/// evaluate to TRUE, FALSE, or NULL. The `selected` set includes rows that are
/// TRUE or NULL. The `nulls` set includes rows that are NULL.
#[derive(Clone, Debug, PartialEq)]
pub enum NullableRowAddrMask {
    AllowList(NullableRowAddrSet),
    BlockList(NullableRowAddrSet),
}

impl NullableRowAddrMask {
    /// A mask that matches no rows (TRUE = ∅, NULL = ∅).
    pub fn allow_nothing() -> Self {
        Self::AllowList(NullableRowAddrSet::empty())
    }

    /// A mask that matches every row (TRUE = universe, NULL = ∅).
    pub fn all_rows() -> Self {
        Self::BlockList(NullableRowAddrSet::empty())
    }

    pub fn selected(&self, row_id: u64) -> bool {
        match self {
            Self::AllowList(NullableRowAddrSet { selected, nulls }) => {
                selected.contains(row_id) && !nulls.contains(row_id)
            }
            Self::BlockList(NullableRowAddrSet { selected, nulls }) => {
                !selected.contains(row_id) && !nulls.contains(row_id)
            }
        }
    }

    pub fn drop_nulls(self) -> RowAddrMask {
        match self {
            Self::AllowList(NullableRowAddrSet { selected, nulls }) => {
                RowAddrMask::AllowList(selected - nulls)
            }
            Self::BlockList(NullableRowAddrSet { selected, nulls }) => {
                RowAddrMask::BlockList(selected | nulls)
            }
        }
    }
}

impl std::ops::Not for NullableRowAddrMask {
    type Output = Self;

    fn not(self) -> Self::Output {
        match self {
            Self::AllowList(set) => Self::BlockList(set),
            Self::BlockList(set) => Self::AllowList(set),
        }
    }
}

impl std::ops::BitAnd for NullableRowAddrMask {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        // Null handling:
        // * null and true -> null
        // * null and null -> null
        // * null and false -> false
        match (self, rhs) {
            (Self::AllowList(a), Self::AllowList(b)) => {
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (a.nulls.clone() & &b.nulls) // null and null -> null
                    | (a.nulls & &b.selected) // null and true -> null
                    | (b.nulls & &a.selected) // true and null -> null
                };
                let selected = a.selected & b.selected;
                Self::AllowList(NullableRowAddrSet { selected, nulls })
            }
            (Self::AllowList(allow), Self::BlockList(block))
            | (Self::BlockList(block), Self::AllowList(allow)) => {
                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (allow.nulls.clone() & &block.nulls) // null and null -> null
                    | (allow.nulls - &block.selected) // null and true -> null
                    | (block.nulls & &allow.selected) // true and null -> null
                };
                let selected = allow.selected - block.selected;
                Self::AllowList(NullableRowAddrSet { selected, nulls })
            }
            (Self::BlockList(a), Self::BlockList(b)) => {
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (a.nulls.clone() & &b.nulls) // null and null -> null
                    | (a.nulls - &b.selected) // null and true -> null
                    | (b.nulls - &a.selected) // true and null -> null
                };
                let selected = a.selected | b.selected;
                Self::BlockList(NullableRowAddrSet { selected, nulls })
            }
        }
    }
}

impl std::ops::BitAnd<&Self> for NullableRowAddrMask {
    type Output = Self;

    fn bitand(self, rhs: &Self) -> Self::Output {
        // Null handling:
        // * null and true -> null
        // * null and null -> null
        // * null and false -> false
        match (self, rhs) {
            (Self::AllowList(mut a), Self::AllowList(b)) => {
                a &= b;
                Self::AllowList(a)
            }
            (Self::AllowList(mut allow), Self::BlockList(block)) => {
                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (allow.nulls.clone() & &block.nulls) // null and null -> null
                        | (allow.nulls - &block.selected) // null and true -> null
                        | (block.nulls.clone() & &allow.selected) // true and null -> null
                };
                allow.selected -= &block.selected;
                Self::AllowList(NullableRowAddrSet {
                    selected: allow.selected,
                    nulls,
                })
            }
            (Self::BlockList(block), Self::AllowList(allow)) => {
                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (allow.nulls.clone() & &block.nulls) // null and null -> null
                        | (allow.nulls.clone() - &block.selected) // null and true -> null
                        | (block.nulls & &allow.selected) // true and null -> null
                };
                let selected = allow.selected.clone() - &block.selected;
                Self::AllowList(NullableRowAddrSet { selected, nulls })
            }
            (Self::BlockList(mut a), Self::BlockList(b)) => {
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (a.nulls.clone() & &b.nulls) // null and null -> null
                        | (a.nulls - &b.selected) // null and true -> null
                        | (b.nulls.clone() - &a.selected) // true and null -> null
                };
                a.selected |= &b.selected;
                Self::BlockList(NullableRowAddrSet {
                    selected: a.selected,
                    nulls,
                })
            }
        }
    }
}

impl std::ops::BitOr for NullableRowAddrMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        // Null handling:
        // * null or true -> true
        // * null or null -> null
        // * null or false -> null
        match (self, rhs) {
            (Self::AllowList(a), Self::AllowList(b)) => {
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    // null or null -> null (excluding rows that are true in either)
                    let true_rows =
                        (a.selected.clone() - &a.nulls) | (b.selected.clone() - &b.nulls);
                    (a.nulls | b.nulls) - true_rows
                };
                let selected = (a.selected | b.selected) | &nulls;
                Self::AllowList(NullableRowAddrSet { selected, nulls })
            }
            (Self::AllowList(allow), Self::BlockList(block))
            | (Self::BlockList(block), Self::AllowList(allow)) => {
                let allow_true = allow.selected.clone() - &allow.nulls;
                let block_false = block.selected.clone() - &block.nulls;

                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    // NULL|FALSE=NULL, FALSE|NULL=NULL, NULL|NULL=NULL, TRUE|NULL=TRUE.
                    // So NULL rows are: (allow NULL & block FALSE) or (block NULL & allow not TRUE).
                    (allow.nulls & &block_false) | (block.nulls - &allow_true)
                };
                let selected = (block_false - &allow_true) | &nulls;
                Self::BlockList(NullableRowAddrSet { selected, nulls })
            }
            (Self::BlockList(a), Self::BlockList(b)) => {
                let a_false = a.selected.clone() - &a.nulls;
                let b_false = b.selected.clone() - &b.nulls;
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    // NULL if: (A NULL & B FALSE) or (A FALSE & B NULL) or (A NULL & B NULL).
                    (a.nulls.clone() & &b_false)
                        | (b.nulls.clone() & &a_false)
                        | (a.nulls & &b.nulls)
                };
                let selected = (a_false & b_false) | &nulls;
                Self::BlockList(NullableRowAddrSet { selected, nulls })
            }
        }
    }
}

impl std::ops::BitOr<&Self> for NullableRowAddrMask {
    type Output = Self;

    fn bitor(self, rhs: &Self) -> Self::Output {
        // Null handling:
        // * null or true -> true
        // * null or null -> null
        // * null or false -> null
        match (self, rhs) {
            (Self::AllowList(mut a), Self::AllowList(b)) => {
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    // null or null -> null (excluding rows that are true in either)
                    let a_true = if a.nulls.is_empty() {
                        Cow::Borrowed(&a.selected)
                    } else {
                        Cow::Owned(a.selected.clone() - &a.nulls)
                    };
                    let b_true = if b.nulls.is_empty() {
                        Cow::Borrowed(&b.selected)
                    } else {
                        Cow::Owned(b.selected.clone() - &b.nulls)
                    };
                    let mut result_nulls = a.nulls | &b.nulls;
                    result_nulls -= a_true.as_ref();
                    result_nulls -= b_true.as_ref();
                    result_nulls
                };
                a.selected |= &b.selected;
                // Preserve invariant: NULL rows may only appear in `nulls` in inputs,
                // so fold resulting `nulls` into `selected` as owned BitOr does.
                if !nulls.is_empty() {
                    a.selected |= &nulls;
                }
                Self::AllowList(NullableRowAddrSet {
                    selected: a.selected,
                    nulls,
                })
            }
            (Self::AllowList(mut allow), Self::BlockList(block)) => {
                if !allow.nulls.is_empty() {
                    allow.selected -= &allow.nulls;
                }
                let mut block_false = block.selected.clone();
                if !block.nulls.is_empty() {
                    block_false -= &block.nulls;
                }
                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (allow.nulls & &block_false) | (block.nulls.clone() - &allow.selected)
                };
                block_false -= &allow.selected;
                if !nulls.is_empty() {
                    block_false |= &nulls;
                }
                Self::BlockList(NullableRowAddrSet {
                    selected: block_false,
                    nulls,
                })
            }
            (Self::BlockList(mut block), Self::AllowList(allow)) => {
                if !block.nulls.is_empty() {
                    block.selected -= &block.nulls;
                }
                let allow_true = if allow.nulls.is_empty() {
                    Cow::Borrowed(&allow.selected)
                } else {
                    Cow::Owned(allow.selected.clone() - &allow.nulls)
                };
                let nulls = if allow.nulls.is_empty() && block.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (allow.nulls.clone() & &block.selected) | (block.nulls - allow_true.as_ref())
                };
                block.selected -= allow_true.as_ref();
                if !nulls.is_empty() {
                    block.selected |= &nulls;
                }
                Self::BlockList(NullableRowAddrSet {
                    selected: block.selected,
                    nulls,
                })
            }
            (Self::BlockList(mut a), Self::BlockList(b)) => {
                if !a.nulls.is_empty() {
                    a.selected -= &a.nulls;
                }
                let b_false = if b.nulls.is_empty() {
                    Cow::Borrowed(&b.selected)
                } else {
                    Cow::Owned(b.selected.clone() - &b.nulls)
                };
                let nulls = if a.nulls.is_empty() && b.nulls.is_empty() {
                    RowAddrTreeMap::new() // Fast path
                } else {
                    (a.nulls.clone() & b_false.as_ref())
                        | (b.nulls.clone() & &a.selected)
                        | (a.nulls & &b.nulls)
                };
                a.selected &= b_false.as_ref();
                if !nulls.is_empty() {
                    a.selected |= &nulls;
                }
                Self::BlockList(NullableRowAddrSet {
                    selected: a.selected,
                    nulls,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;
    use roaring::RoaringBitmap;

    use super::*;

    fn rows(ids: &[u64]) -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter(ids)
    }

    fn nullable_set(selected: &[u64], nulls: &[u64]) -> NullableRowAddrSet {
        NullableRowAddrSet::new(rows(selected), rows(nulls))
    }

    fn allow(selected: &[u64], nulls: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::AllowList(nullable_set(selected, nulls))
    }

    fn block(selected: &[u64], nulls: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::BlockList(nullable_set(selected, nulls))
    }

    fn assert_mask_selects(mask: &NullableRowAddrMask, selected: &[u64], not_selected: &[u64]) {
        for &id in selected {
            assert!(mask.selected(id), "Expected row {} to be selected", id);
        }
        for &id in not_selected {
            assert!(!mask.selected(id), "Expected row {} to NOT be selected", id);
        }
    }

    #[test]
    fn test_not_with_nulls() {
        // Test case from issue #4756: x != 5 on data [0, 5, null]
        // x = 5 should return: AllowList with selected=[1,2], nulls=[2]
        // NOT(x = 5) should return: BlockList with selected=[1,2], nulls=[2]
        // selected() should return TRUE for row 0, FALSE for rows 1 and 2
        let mask = allow(&[1, 2], &[2]);
        let not_mask = !mask;

        // Row 0: selected (x=0, which is != 5)
        // Row 1: NOT selected (x=5, which is == 5)
        // Row 2: NOT selected (x=null, comparison result is null)
        assert_mask_selects(&not_mask, &[0], &[1, 2]);
    }

    #[test]
    fn test_and_with_nulls() {
        // Test Kleene AND logic: true AND null = null, false AND null = false

        // Case 1: TRUE mask AND mask with nulls
        let true_mask = allow(&[0, 1, 2, 3, 4], &[]);
        let null_mask = allow(&[0, 1, 2, 3, 4], &[1, 3]);
        let result = true_mask & null_mask.clone();

        // TRUE AND TRUE = TRUE; TRUE AND NULL = NULL (filtered out)
        assert_mask_selects(&result, &[0, 2, 4], &[1, 3]);

        // Case 2: FALSE mask AND mask with nulls
        let false_mask = block(&[0, 1, 2, 3, 4], &[]);
        let result = false_mask & null_mask;

        // FALSE AND anything = FALSE
        assert_mask_selects(&result, &[], &[0, 1, 2, 3, 4]);

        // Case 3: Both masks have nulls - union of null sets
        let mask1 = allow(&[0, 1, 2], &[1]);
        let mask2 = allow(&[0, 2, 3], &[2]);
        let result = mask1 & mask2;

        // Only row 0 is TRUE in both; rows 1,2 are null in at least one; row 3 not in first
        assert_mask_selects(&result, &[0], &[1, 2, 3]);
    }

    #[test]
    fn test_or_with_nulls() {
        // Test Kleene OR logic: true OR null = true, false OR null = null

        // Case 1: FALSE mask OR mask with nulls
        let false_mask = block(&[0, 1, 2], &[]);
        let null_mask = allow(&[0, 1, 2], &[1, 2]);
        let result = false_mask | null_mask.clone();

        // FALSE OR TRUE = TRUE; FALSE OR NULL = NULL (filtered out)
        assert_mask_selects(&result, &[0], &[1, 2]);

        // Case 2: TRUE mask OR mask with nulls
        let true_mask = allow(&[0, 1, 2], &[]);
        let result = true_mask | null_mask;

        // TRUE OR anything = TRUE
        assert_mask_selects(&result, &[0, 1, 2], &[]);

        // Case 3: Both have nulls
        let mask1 = block(&[0, 1, 2, 3], &[1, 2]);
        let mask2 = block(&[0, 1, 2, 3], &[2, 3]);
        let result = mask1 | mask2;

        // Row 0: FALSE in both; Rows 1,2,3: NULL in at least one
        assert_mask_selects(&result, &[], &[0, 1, 2, 3]);
    }

    #[test]
    fn test_or_allow_block_keeps_block_nulls() {
        // Allow|Block OR must preserve NULLs from block even when block.selected is empty.
        // allow: TRUE=[1], NULL=[0]; block: FALSE=[], NULL=[0]
        let allow_mask = allow(&[1], &[0]);
        let block_mask = block(&[], &[0]);
        let result = allow_mask | block_mask;

        // Row 1 is TRUE; row 0 remains NULL (not selected)
        assert_mask_selects(&result, &[1], &[0]);
    }

    #[test]
    fn test_or_allow_block_keeps_block_nulls_with_false_rows() {
        // Ensure FALSE stays FALSE and NULL stays NULL when both appear on the block side.
        // allow: TRUE=[2], NULL=[]; block: FALSE=[1], NULL=[0]
        let allow_mask = allow(&[2], &[]);
        let block_mask = block(&[1], &[0]);
        let result = allow_mask | block_mask;

        // Row 2 is TRUE; row 1 is FALSE; row 0 remains NULL (not selected)
        assert_mask_selects(&result, &[2], &[0, 1]);
    }

    #[test]
    fn test_or_block_block_true_overrides_null() {
        // TRUE OR NULL should be TRUE, even when both sides are BlockList.
        let true_mask = block(&[], &[]);
        let null_mask = block(&[], &[0]);
        let result = true_mask | null_mask;

        // Row 0 should be TRUE.
        assert_mask_selects(&result, &[0], &[]);
    }

    #[test]
    fn test_row_selection_bit_or() {
        // [T, N, T, N, F, F, F]
        let left = nullable_set(&[1, 2, 3, 4], &[2, 4]);
        // [F, F, T, N, T, N, N]
        let right = nullable_set(&[3, 4, 5, 6], &[4, 6, 7]);
        // [T, N, T, N, T, N, N]
        let expected_true = rows(&[1, 3, 5]);
        let expected_nulls = rows(&[2, 4, 6, 7]);

        let mut result = left.clone();
        result |= &right;
        assert_eq!(&result.true_rows(), &expected_true);
        assert_eq!(result.null_rows(), &expected_nulls);

        // Commutative property holds
        let mut result = right.clone();
        result |= &left;
        assert_eq!(&result.true_rows(), &expected_true);
        assert_eq!(result.null_rows(), &expected_nulls);
    }

    #[test]
    fn test_row_selection_bit_and() {
        // [T, N, T, N, F, F, F]
        let left = nullable_set(&[1, 2, 3, 4], &[2, 4]);
        // [F, F, T, N, T, N, N]
        let right = nullable_set(&[3, 4, 5, 6], &[4, 6, 7]);
        // [F, F, T, N, F, F, F]
        let expected_true = rows(&[3]);
        let expected_nulls = rows(&[4]);

        let mut result = left.clone();
        result &= &right;
        assert_eq!(&result.true_rows(), &expected_true);
        assert_eq!(result.null_rows(), &expected_nulls);

        // Commutative property holds
        let mut result = right.clone();
        result &= &left;
        assert_eq!(&result.true_rows(), &expected_true);
        assert_eq!(result.null_rows(), &expected_nulls);
    }

    #[test]
    fn test_union_all() {
        // Union all is basically a series of ORs.
        // [T, T, T, N, N, N, F, F, F]
        let set1 = nullable_set(&[1, 2, 3, 4], &[4, 5, 6]);
        // [T, N, F, T, N, F, T, N, F]
        let set2 = nullable_set(&[1, 4, 7, 8], &[2, 5, 8]);
        let set3 = NullableRowAddrSet::empty();

        let result = NullableRowAddrSet::union_all(&[set1, set2, set3]);

        // [T, T, T, T, N, N, T, N, F]
        assert_eq!(&result.true_rows(), &rows(&[1, 2, 3, 4, 7]));
        assert_eq!(result.null_rows(), &rows(&[5, 6, 8]));
    }

    #[test]
    fn test_partial_eq_semantic_equivalence() {
        // Two representations of "row 5 is NULL, nothing is TRUE":
        //   a: selected={5}, nulls={5}  (NULL row also in selected)
        //   b: selected={},  nulls={5}  (NULL row only in nulls)
        // Both decode to the same Kleene state on every row, so they must
        // compare equal under semantic PartialEq.
        let a = NullableRowAddrSet::new(rows(&[5]), rows(&[5]));
        let b = NullableRowAddrSet::new(rows(&[]), rows(&[5]));
        assert_eq!(a, b);
        assert_eq!(a.true_rows(), b.true_rows());
        assert_eq!(a.null_rows(), b.null_rows());
    }

    proptest! {
        #[test]
        fn equality_matches_independent_three_valued_sets(
            selected_left in prop::collection::btree_set(0_u64..24, 0..24),
            selected_right in prop::collection::btree_set(0_u64..24, 0..24),
            nulls_left in prop::collection::btree_set(0_u64..24, 0..24),
            nulls_right in prop::collection::btree_set(0_u64..24, 0..24),
        ) {
            // Spread a small independent universe over multiple physical fragments.
            let address = |id: &u64| ((*id / 8) << 32) | (*id % 8);
            let make_set = |selected: &BTreeSet<u64>, nulls: &BTreeSet<u64>| {
                NullableRowAddrSet::new(
                    selected.iter().map(address).collect(),
                    nulls.iter().map(address).collect(),
                )
            };
            let left = make_set(&selected_left, &nulls_left);
            let right = make_set(&selected_right, &nulls_right);
            let expected_equal = nulls_left == nulls_right
                && selected_left.difference(&nulls_left).eq(selected_right.difference(&nulls_right));
            prop_assert_eq!(left == right, expected_equal);

            // Including or excluding NULL rows from selected must not affect equality,
            // including when the equivalent masks pass through Boolean operators.
            let equivalent = make_set(
                &selected_left.symmetric_difference(&nulls_left).copied().collect(),
                &nulls_left,
            );
            prop_assert_eq!(&left, &equivalent);
            let left = NullableRowAddrMask::AllowList(left);
            let equivalent = NullableRowAddrMask::AllowList(equivalent);
            let right = NullableRowAddrMask::AllowList(right);
            prop_assert_eq!(!left.clone(), !equivalent.clone());
            prop_assert_eq!(left.clone() & right.clone(), equivalent.clone() & right.clone());
            prop_assert_eq!(left | right.clone(), equivalent | right);
        }
    }

    #[test]
    fn equality_accepts_equivalent_fragment_encodings() {
        let selected = rows(&[1, 2]);
        let mut empty_nulls = RowAddrTreeMap::new();
        empty_nulls.insert_bitmap(0, RoaringBitmap::new());
        assert_eq!(
            NullableRowAddrSet::new(selected.clone(), RowAddrTreeMap::new()),
            NullableRowAddrSet::new(selected.clone(), empty_nulls),
        );

        let mut full_nulls = RowAddrTreeMap::new();
        full_nulls.insert_fragment(0);
        let mut explicit_nulls = RowAddrTreeMap::new();
        explicit_nulls.insert_bitmap(0, RoaringBitmap::full());
        assert_eq!(
            NullableRowAddrSet::new(selected.clone(), full_nulls),
            NullableRowAddrSet::new(selected, explicit_nulls),
        );
    }

    #[test]
    fn equality_handles_full_and_missing_fragments() {
        let mut full = RowAddrTreeMap::new();
        full.insert_fragment(7);
        let mut selected = RowAddrTreeMap::new();
        selected.insert_bitmap(7, RoaringBitmap::from([0, u32::MAX]));
        let empty = RowAddrTreeMap::new();
        let all_null = NullableRowAddrSet::new(full.clone(), full.clone());
        assert_eq!(
            all_null,
            NullableRowAddrSet::new(empty.clone(), full.clone())
        );
        assert_eq!(
            all_null,
            NullableRowAddrSet::new(selected.clone(), full.clone())
        );
        assert_ne!(
            NullableRowAddrSet::new(full.clone(), empty.clone()),
            NullableRowAddrSet::new(selected.clone(), empty.clone()),
        );
        assert_eq!(
            NullableRowAddrSet::new(selected.clone(), selected.clone()),
            NullableRowAddrSet::new(empty.clone(), selected.clone()),
        );
        assert_ne!(
            NullableRowAddrSet::new(full, selected.clone()),
            NullableRowAddrSet::new(empty, selected),
        );

        // The only non-NULL offsets are the two u32 boundaries. Comparing a
        // full fragment against those explicit offsets must not expand Full.
        let mut null_offsets = RoaringBitmap::full();
        null_offsets.remove(0);
        null_offsets.remove(u32::MAX);
        let mut nulls = RowAddrTreeMap::new();
        nulls.insert_bitmap(7, null_offsets);
        let mut full = RowAddrTreeMap::new();
        full.insert_fragment(7);
        let mut boundaries = RowAddrTreeMap::new();
        boundaries.insert_bitmap(7, RoaringBitmap::from([0, u32::MAX]));
        assert_eq!(
            NullableRowAddrSet::new(full, nulls.clone()),
            NullableRowAddrSet::new(boundaries, nulls),
        );
    }

    #[test]
    fn dense_bounds_detect_equal_and_unequal_bitsets() {
        use crate::{MaskDomain, NullableIndexExprResult};

        let mask = |bitmap, blocked| {
            let mut selected = RowAddrTreeMap::new();
            selected.insert_bitmap(6, (0..16_384).step_by(2).collect());
            selected.insert_bitmap(7, bitmap);
            let selected = NullableRowAddrSet::new(selected, RowAddrTreeMap::new());
            if blocked {
                NullableRowAddrMask::BlockList(selected)
            } else {
                NullableRowAddrMask::AllowList(selected)
            }
        };

        let dense: RoaringBitmap = (0..131_072).step_by(2).collect();
        let equal = RoaringBitmap::from_lsb0_bytes(0, &vec![0x55; 16_384]);
        let other_keys: RoaringBitmap = (65_536..196_608).step_by(2).collect();

        let mut early_difference = dense.clone();
        early_difference.remove(0);
        early_difference.insert(1);
        let mut late_difference = dense.clone();
        late_difference.remove(131_070);
        late_difference.insert(131_071);

        for domain in [MaskDomain::RowAddress, MaskDomain::RowId] {
            for blocked in [false, true] {
                let original = mask(dense.clone(), blocked);
                let same = mask(equal.clone(), blocked);
                assert_eq!(original, same);
                assert_eq!(same, original);
                let canonical =
                    NullableIndexExprResult::new(original.clone(), same).with_domain(domain);
                assert!(canonical.is_exact());
                assert_eq!(canonical.domain, domain);

                for unequal in [&early_difference, &late_difference, &other_keys] {
                    let unequal = mask(unequal.clone(), blocked);
                    assert_ne!(original, unequal);
                    assert_ne!(unequal, original);
                }

                // Vector prefilter bounds are nested even when the bitsets differ.
                let mut subset = dense.clone();
                subset.remove(131_070);
                let (lower, upper) = if blocked {
                    (original, mask(subset, blocked))
                } else {
                    (mask(subset, blocked), original)
                };
                assert!(
                    !NullableIndexExprResult::new(lower, upper)
                        .with_domain(domain)
                        .is_exact()
                );
            }
        }
    }

    #[test]
    fn equality_preserves_full_bitmap_and_container_boundaries() {
        let set = |bitmap| {
            let mut selected = RowAddrTreeMap::new();
            selected.insert_bitmap(6, (0..16_384).step_by(2).collect());
            selected.insert_bitmap(7, bitmap);
            NullableRowAddrSet::new(selected, RowAddrTreeMap::new())
        };
        let full = set(RoaringBitmap::full());
        let mut full_fragment = RowAddrTreeMap::new();
        full_fragment.insert_bitmap(6, (0..16_384).step_by(2).collect());
        full_fragment.insert_fragment(7);
        let full_fragment = NullableRowAddrSet::new(full_fragment, RowAddrTreeMap::new());
        assert!(full == full.clone());
        assert!(full == full_fragment && full_fragment == full);

        let bitset = set((0..65_536).step_by(2).collect());
        assert!(full != bitset && bitset != full);

        // Roaring 0.11.5 can encode exactly 4,096 values as a bitset or an
        // array. Its equality rejects that pairing, even with the same rows.
        let boundary_bitset = set(RoaringBitmap::from_lsb0_bytes(0, &[0x55; 1024]));
        let boundary_array = set((0..8192).step_by(2).collect());
        assert_ne!(boundary_bitset, boundary_array);
        assert_ne!(boundary_array, boundary_bitset);

        let mut run: RoaringBitmap = (0..8192).collect();
        run.optimize();
        let mut uncompressed = run.clone();
        assert!(uncompressed.remove_run_compression());
        let run = set(run);
        let uncompressed = set(uncompressed);
        assert_eq!(run, uncompressed);
        assert_eq!(uncompressed, run);
    }

    #[test]
    fn test_union_all_true_overrides_null() {
        // Critical conflict case: row 5 is TRUE in set1 but NULL in set2.
        // Kleene: TRUE ∨ NULL = TRUE → row 5 must end up TRUE, not NULL.
        let set1 = nullable_set(&[5], &[]);
        let set2 = nullable_set(&[5], &[5]);

        let result = NullableRowAddrSet::union_all(&[set1, set2]);

        assert_eq!(result.true_rows(), rows(&[5]));
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_union_all_null_only_input() {
        // Input where a row is NULL but NOT in `selected` (the type allows
        // `selected` to be a strict subset of TRUE ∪ NULL).
        let set1 = NullableRowAddrSet::new(rows(&[]), rows(&[5]));
        let set2 = NullableRowAddrSet::new(rows(&[1]), rows(&[]));

        let result = NullableRowAddrSet::union_all(&[set1, set2]);

        assert_eq!(result.true_rows(), rows(&[1]));
        assert_eq!(result.null_rows(), &rows(&[5]));
    }

    #[test]
    fn test_union_all_all_null_for_a_row() {
        // Every input marks row 7 as NULL; nothing makes it TRUE.
        let set1 = nullable_set(&[7], &[7]);
        let set2 = nullable_set(&[7], &[7]);
        let set3 = NullableRowAddrSet::new(rows(&[]), rows(&[7]));

        let result = NullableRowAddrSet::union_all(&[set1, set2, set3]);

        assert!(result.true_rows().is_empty());
        assert_eq!(result.null_rows(), &rows(&[7]));
    }

    #[test]
    fn test_union_all_empty_inputs() {
        let result = NullableRowAddrSet::union_all(&[]);
        assert!(result.true_rows().is_empty());
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_union_all_single_input() {
        // One input → state of every row preserved.
        let set = nullable_set(&[1, 2, 3, 4], &[2, 4]);
        let result = NullableRowAddrSet::union_all(std::slice::from_ref(&set));

        assert_eq!(result.true_rows(), rows(&[1, 3]));
        assert_eq!(result.null_rows(), &rows(&[2, 4]));
    }

    #[test]
    fn test_union_all_all_empty_inputs() {
        let inputs = [
            NullableRowAddrSet::empty(),
            NullableRowAddrSet::empty(),
            NullableRowAddrSet::empty(),
        ];
        let result = NullableRowAddrSet::union_all(&inputs);
        assert!(result.true_rows().is_empty());
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_union_all_disjoint_inputs() {
        // No row appears in more than one input.
        let set1 = nullable_set(&[1, 2], &[2]);
        let set2 = nullable_set(&[10, 11], &[11]);
        let set3 = nullable_set(&[20], &[]);

        let result = NullableRowAddrSet::union_all(&[set1, set2, set3]);

        assert_eq!(result.true_rows(), rows(&[1, 10, 20]));
        assert_eq!(result.null_rows(), &rows(&[2, 11]));
    }

    #[test]
    fn test_union_all_three_state_row() {
        // Same row 42 across three inputs in three different states:
        //   set1: TRUE   set2: NULL   set3: FALSE
        // Kleene OR: TRUE ∨ NULL ∨ FALSE = TRUE.
        let set1 = nullable_set(&[42], &[]);
        let set2 = nullable_set(&[42], &[42]);
        let set3 = NullableRowAddrSet::empty();

        let result = NullableRowAddrSet::union_all(&[set1, set2, set3]);

        assert_eq!(result.true_rows(), rows(&[42]));
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_union_all_matches_repeated_bitor() {
        // union_all(a, b, c) must equal ((a | b) | c) — same Kleene operator,
        // applied pairwise via the independently-implemented BitOrAssign.
        let set1 = nullable_set(&[1, 2, 3, 4], &[4, 5, 6]);
        let set2 = nullable_set(&[1, 4, 7, 8], &[2, 5, 8]);
        let set3 = nullable_set(&[2, 6, 10], &[6, 10]);

        let via_union_all =
            NullableRowAddrSet::union_all(&[set1.clone(), set2.clone(), set3.clone()]);

        let mut via_bitor = set1;
        via_bitor |= &set2;
        via_bitor |= &set3;

        assert_eq!(via_union_all.true_rows(), via_bitor.true_rows());
        assert_eq!(via_union_all.null_rows(), via_bitor.null_rows());
    }

    #[test]
    fn test_nullable_row_addr_set_with_nulls() {
        let set = NullableRowAddrSet::new(rows(&[1, 2, 3]), RowAddrTreeMap::new());
        let set_with_nulls = set.with_nulls(rows(&[2]));

        assert!(set_with_nulls.selected(1) && set_with_nulls.selected(3));
        assert!(!set_with_nulls.selected(2)); // null
    }

    #[test]
    fn test_nullable_row_addr_set_len_and_is_empty() {
        let set = nullable_set(&[1, 2, 3, 4, 5], &[2, 4]);

        // len() returns count of TRUE rows (selected - nulls)
        assert_eq!(set.len(), Some(3)); // 1, 3, 5
        assert!(!set.is_empty());

        let empty_set = NullableRowAddrSet::empty();
        assert!(empty_set.is_empty());
        assert_eq!(empty_set.len(), Some(0));
    }

    #[test]
    fn test_nullable_row_addr_set_selected() {
        let set = nullable_set(&[1, 2, 3], &[2]);

        // selected() returns true only for TRUE rows (in selected and not in nulls)
        assert!(set.selected(1) && set.selected(3));
        assert!(!set.selected(2)); // null
        assert!(!set.selected(4)); // not in selected
    }

    #[test]
    fn test_nullable_row_addr_set_partial_eq() {
        let set1 = nullable_set(&[1, 2, 3], &[2]);
        let set2 = nullable_set(&[1, 2, 3], &[2]);
        // set3 has same true_rows but different nulls
        let set3 = nullable_set(&[1, 3], &[3]);

        assert_eq!(set1, set2);
        assert_ne!(set1, set3); // different nulls
    }

    #[test]
    fn test_nullable_row_addr_set_bitand_fast_path() {
        // Test fast path when both have no nulls
        let set1 = nullable_set(&[1, 2, 3], &[]);
        let set2 = nullable_set(&[2, 3, 4], &[]);

        let mut result = set1;
        result &= &set2;

        // Intersection: [2, 3]
        assert!(result.selected(2) && result.selected(3));
        assert!(!result.selected(1) && !result.selected(4));
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_nullable_row_addr_set_bitor_fast_path() {
        // Test fast path when both have no nulls
        let set1 = nullable_set(&[1, 2], &[]);
        let set2 = nullable_set(&[3, 4], &[]);

        let mut result = set1;
        result |= &set2;

        // Union: [1, 2, 3, 4]
        for id in [1, 2, 3, 4] {
            assert!(result.selected(id));
        }
        assert!(result.null_rows().is_empty());
    }

    #[test]
    fn test_nullable_row_id_mask_drop_nulls() {
        // Test drop_nulls for AllowList
        let allow_mask = allow(&[1, 2, 3, 4], &[2, 4]);
        let dropped = allow_mask.drop_nulls();
        // Should be AllowList([1, 3]) after removing nulls
        assert!(dropped.selected(1) && dropped.selected(3));
        assert!(!dropped.selected(2) && !dropped.selected(4));

        // Test drop_nulls for BlockList
        let block_mask = block(&[1, 2], &[3]);
        let dropped = block_mask.drop_nulls();
        // BlockList: blocked = [1, 2] | [3] = [1, 2, 3]
        assert!(!dropped.selected(1) && !dropped.selected(2) && !dropped.selected(3));
        assert!(dropped.selected(4) && dropped.selected(5));
    }

    #[test]
    fn test_nullable_row_id_mask_not_blocklist() {
        let block_mask = block(&[1, 2], &[2]);
        let not_mask = !block_mask;

        // NOT(BlockList) = AllowList
        assert!(matches!(not_mask, NullableRowAddrMask::AllowList(_)));
    }

    #[test]
    fn test_nullable_row_id_mask_bitand_allow_allow_fast_path() {
        // Test AllowList & AllowList with no nulls (fast path)
        let mask1 = allow(&[1, 2, 3], &[]);
        let mask2 = allow(&[2, 3, 4], &[]);

        let result = mask1 & mask2;
        assert_mask_selects(&result, &[2, 3], &[1, 4]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitand_allow_block() {
        let allow_mask = allow(&[1, 2, 3, 4, 5], &[2]);
        let block_mask = block(&[3, 4], &[4]);

        let result = allow_mask & block_mask;
        // allow: T=[1,3,4,5], N=[2]
        // block: F=[3,4], N=[4]
        // T & T = T; N & T = N (filtered); T & F = F; T & N = N (filtered)
        assert_mask_selects(&result, &[1, 5], &[2, 3, 4]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitand_allow_block_fast_path() {
        // Test AllowList & BlockList fast path (no nulls)
        let allow_mask = allow(&[1, 2, 3], &[]);
        let block_mask = block(&[2], &[]);

        let result = allow_mask & block_mask;
        assert_mask_selects(&result, &[1, 3], &[2]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitand_block_block() {
        let block1 = block(&[1, 2], &[2]);
        let block2 = block(&[2, 3], &[3]);

        let result = block1 & block2;
        // block1: F=[1], N=[2]; block2: F=[2], N=[3]
        // F & T = F; N & F = F; T & N = N (filtered); T & T = T
        assert_mask_selects(&result, &[4], &[1, 2, 3]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitand_block_block_fast_path() {
        // Test BlockList & BlockList fast path (no nulls)
        let block1 = block(&[1], &[]);
        let block2 = block(&[2], &[]);

        let result = block1 & block2;
        assert_mask_selects(&result, &[3], &[1, 2]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitor_allow_allow_fast_path() {
        // Test AllowList | AllowList with no nulls (fast path)
        let mask1 = allow(&[1, 2], &[]);
        let mask2 = allow(&[3, 4], &[]);

        let result = mask1 | mask2;
        assert_mask_selects(&result, &[1, 2, 3, 4], &[5]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitor_allow_block() {
        let allow_mask = allow(&[1, 2, 3], &[2]);
        let block_mask = block(&[1, 4], &[4]);

        let result = allow_mask | block_mask;
        // allow: T=[1,3], N=[2]; block: F=[1], N=[4], T=everything else
        // T|F=T, T|T=T, N|T=T
        assert_mask_selects(&result, &[1, 2, 3], &[]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitor_allow_block_fast_path() {
        // Test AllowList | BlockList fast path (no nulls)
        let allow_mask = allow(&[1], &[]);
        let block_mask = block(&[2], &[]);

        let result = allow_mask | block_mask;
        // AllowList([1]) | BlockList([2]) = BlockList([2] - [1]) = BlockList([2])
        assert_mask_selects(&result, &[1, 3], &[2]);
    }

    #[test]
    fn test_nullable_row_id_mask_bitor_block_block_fast_path() {
        // Test BlockList | BlockList with no nulls (fast path)
        let block1 = block(&[1, 2], &[]);
        let block2 = block(&[2, 3], &[]);

        let result = block1 | block2;
        // OR of BlockLists: BlockList([1,2] & [2,3]) = BlockList([2])
        assert_mask_selects(&result, &[1, 3, 4], &[2]);
    }

    #[test]
    fn test_borrowed_rhs_ops_match_owned_all_variants() {
        // Include rows where NULL appears in `selected` and where NULL appears ONLY in `nulls`.
        let cases = [
            allow(&[1, 2, 3], &[]),
            allow(&[1, 2, 3], &[2]),
            allow(&[1, 3], &[2, 4]),
            allow(&[], &[5]),
            allow(&[], &[]),
            block(&[1, 2, 3], &[]),
            block(&[1, 2, 3], &[2]),
            block(&[1, 3], &[2, 4]),
            block(&[], &[5]),
            block(&[], &[]),
        ];

        for lhs in &cases {
            for rhs in &cases {
                let owned_and = lhs.clone() & rhs.clone();
                let borrowed_and = lhs.clone() & rhs;
                assert_eq!(
                    borrowed_and, owned_and,
                    "AND mismatch for {lhs:?} & {rhs:?}"
                );
                assert_eq!(
                    !borrowed_and.clone(),
                    !owned_and.clone(),
                    "NOT(AND) mismatch for {lhs:?} & {rhs:?}"
                );

                let owned_or = lhs.clone() | rhs.clone();
                let borrowed_or = lhs.clone() | rhs;
                assert_eq!(borrowed_or, owned_or, "OR mismatch for {lhs:?} | {rhs:?}");
                assert_eq!(
                    !borrowed_or.clone(),
                    !owned_or.clone(),
                    "NOT(OR) mismatch for {lhs:?} | {rhs:?}"
                );

                // Specifically verify `selected` includes `nulls` after BitOr (preserving
                // the invariant when NULL was only in `nulls`).
                let (borrowed_sel, borrowed_nulls) = match &borrowed_or {
                    NullableRowAddrMask::AllowList(s) | NullableRowAddrMask::BlockList(s) => {
                        (s.selected_rows(), s.null_rows())
                    }
                };
                assert!(
                    (borrowed_nulls.clone() - borrowed_sel).is_empty(),
                    "BitOr must keep nulls inside selected: {borrowed_or:?}"
                );
            }
        }
    }

    #[test]
    fn selections_equal_except_nulls_covers_all_subset_and_null_branches() {
        let map = |frag: u32, bitmap: RoaringBitmap| {
            let mut m = RowAddrTreeMap::new();
            m.insert_bitmap(frag, bitmap);
            m
        };
        let eq = |left: RoaringBitmap, right: RoaringBitmap, nulls: RoaringBitmap| {
            let a = NullableRowAddrSet::new(map(0, left), map(0, nulls.clone()));
            let b = NullableRowAddrSet::new(map(0, right), map(0, nulls));
            a == b
        };
        let bm = |vals: &[u32]| vals.iter().copied().collect::<RoaringBitmap>();

        // left == right with non-empty nulls
        assert!(eq(bm(&[1, 2, 3]), bm(&[1, 2, 3]), bm(&[2, 9])));

        // nulls.is_empty() (including an explicit empty fragment entry in nulls)
        assert!(eq(bm(&[1, 2, 3]), bm(&[1, 2, 3]), RoaringBitmap::new()));
        assert!(!eq(bm(&[1, 2, 3]), bm(&[1, 2, 4]), RoaringBitmap::new()));

        // right ⊂ left: equal-except-nulls and unequal-except-nulls
        assert!(eq(bm(&[1, 2, 3, 4]), bm(&[1, 3]), bm(&[2, 4, 8])));
        assert!(!eq(bm(&[1, 2, 3, 4]), bm(&[1, 3]), bm(&[2, 8])));

        // left ⊂ right: equal-except-nulls and unequal-except-nulls
        assert!(eq(bm(&[1, 3]), bm(&[1, 2, 3, 4]), bm(&[2, 4, 8])));
        assert!(!eq(bm(&[1, 3]), bm(&[1, 2, 3, 4]), bm(&[4, 8])));

        // Incomparable (neither subset): equal-except-nulls
        assert!(eq(bm(&[1, 2, 5]), bm(&[1, 3, 5]), bm(&[2, 3])));
        // Incomparable: unequal with same non-null cardinality
        assert!(!eq(bm(&[1, 2, 5]), bm(&[1, 3, 5]), bm(&[9])));
        // Incomparable: unequal with different non-null cardinality
        assert!(!eq(bm(&[1, 2, 5]), bm(&[1, 3, 4, 5]), bm(&[2])));

        // Dense bitset + sparse array + run container mix across multiple fragments
        let dense_sel: RoaringBitmap = (0..1_u32 << 18).step_by(2).collect();
        let dense_nulls: RoaringBitmap = (0..1_u32 << 18).step_by(8).collect();
        let mut run_sel: RoaringBitmap = (0..8192_u32).collect();
        run_sel.optimize();
        let run_nulls = bm(&[0, 1, 100, 8191]);
        let sparse_sel = bm(&[10, 20, 30, 40]);
        let sparse_nulls = bm(&[20, 40]);

        let mut sel_a = RowAddrTreeMap::new();
        let mut sel_b = RowAddrTreeMap::new();
        let mut nulls_map = RowAddrTreeMap::new();
        for (frag, s, n) in [
            (0_u32, dense_sel, dense_nulls),
            (1, run_sel, run_nulls),
            (2, sparse_sel, sparse_nulls),
        ] {
            sel_a.insert_bitmap(frag, s.clone());
            sel_b.insert_bitmap(frag, &s - &n);
            nulls_map.insert_bitmap(frag, n);
        }
        let set_a = NullableRowAddrSet::new(sel_a, nulls_map.clone());
        let set_b = NullableRowAddrSet::new(sel_b, nulls_map);
        assert_eq!(set_a, set_b);
        assert_eq!(set_b, set_a);

        // Dense nulls inequality must return false.
        let mut other_nulls = set_a.null_rows().clone();
        other_nulls.remove(16);
        let set_c = set_a.clone().with_nulls(other_nulls);
        assert_ne!(set_a, set_c);
        assert_ne!(set_c, set_a);

        // Mixed sparse fragment 0 + dense later fragments with equal cardinality and nulls.
        let mut mixed_left = RowAddrTreeMap::new();
        let mut mixed_nulls = RowAddrTreeMap::new();
        mixed_left.insert_bitmap(0, bm(&[1, 3, 5]));
        mixed_nulls.insert_bitmap(0, bm(&[5]));
        for frag in 1..4_u32 {
            mixed_left.insert_bitmap(frag, (0..1_u32 << 18).step_by(2).collect());
            mixed_nulls.insert_bitmap(frag, bm(&[0]));
        }
        let mut mixed_right_equal = mixed_left.clone();
        mixed_right_equal.remove(2_u64 << 32);
        let mixed_a = NullableRowAddrSet::new(mixed_left.clone(), mixed_nulls.clone());
        let mixed_b = NullableRowAddrSet::new(mixed_right_equal, mixed_nulls.clone());
        assert_eq!(mixed_a, mixed_b);
        assert_eq!(mixed_b, mixed_a);

        let mut mixed_right_unequal = mixed_left;
        mixed_right_unequal.remove((3_u64 << 32) | 2);
        let mixed_c = NullableRowAddrSet::new(mixed_right_unequal, mixed_nulls);
        assert_ne!(mixed_a, mixed_c);
        assert_ne!(mixed_c, mixed_a);
    }

    #[test]
    fn nullable_set_eq_mixed_containers_within_bitmap() {
        // Bitset + array within a single bitmap.
        let mut bitset_array = (0..1_u32 << 18).step_by(2).collect::<RoaringBitmap>();
        bitset_array.insert(1 << 18);

        // Bitset + run within a single bitmap.
        let mut bitset_run = (0..1_u32 << 16).step_by(2).collect::<RoaringBitmap>();
        bitset_run.insert_range((1 << 16)..(2 << 16));

        // Bitset + array + run within a single bitmap.
        let mut bitset_array_run = (0..1_u32 << 16).step_by(2).collect::<RoaringBitmap>();
        bitset_array_run.insert(1 << 16);
        bitset_array_run.insert_range((2 << 16)..(3 << 16));

        for (base, diff_remove, diff_insert) in [
            (bitset_array, 20_u32, 21_u32),
            (bitset_run, 20, 21),
            (bitset_array_run, 20, 21),
        ] {
            let mut unequal_same_len = base.clone();
            unequal_same_len.remove(diff_remove);
            unequal_same_len.insert(diff_insert);

            let mut proper_subset = base.clone();
            proper_subset.remove(0);

            for null_bm in [RoaringBitmap::new(), RoaringBitmap::from([0_u32])] {
                let is_empty_null = null_bm.is_empty();
                let mut sel_l = RowAddrTreeMap::new();
                let mut sel_eq = RowAddrTreeMap::new();
                let mut sel_ne = RowAddrTreeMap::new();
                let mut sel_sub = RowAddrTreeMap::new();
                let mut nulls = RowAddrTreeMap::new();

                sel_l.insert_bitmap(0, RoaringBitmap::from([0_u32, 2]));
                sel_eq.insert_bitmap(0, RoaringBitmap::from([0_u32, 2]));
                sel_ne.insert_bitmap(0, RoaringBitmap::from([0_u32, 2]));
                sel_sub.insert_bitmap(0, RoaringBitmap::from([0_u32, 2]));
                nulls.insert_bitmap(0, null_bm.clone());

                for frag in 1..4_u32 {
                    sel_l.insert_bitmap(frag, base.clone());
                    sel_eq.insert_bitmap(frag, base.clone());
                    sel_ne.insert_bitmap(
                        frag,
                        if frag == 3 {
                            unequal_same_len.clone()
                        } else {
                            base.clone()
                        },
                    );
                    sel_sub.insert_bitmap(frag, proper_subset.clone());
                    nulls.insert_bitmap(frag, null_bm.clone());
                }

                let a = NullableRowAddrSet::new(sel_l, nulls.clone());
                let b = NullableRowAddrSet::new(sel_eq, nulls.clone());
                let c = NullableRowAddrSet::new(sel_ne, nulls.clone());
                let d = NullableRowAddrSet::new(sel_sub, nulls);

                assert_eq!(a, b);
                assert_eq!(b, a);
                assert_ne!(a, c);
                assert_ne!(c, a);
                assert_eq!(a == d, !is_empty_null);
                assert_eq!(d == a, !is_empty_null);
            }
        }
    }

    proptest! {
        #[test]
        fn nullable_set_eq_matches_true_rows_differential_oracle(
            selected_left in prop::collection::btree_set(0_u64..48, 0..48),
            selected_right in prop::collection::btree_set(0_u64..48, 0..48),
            nulls in prop::collection::btree_set(0_u64..48, 0..48),
        ) {
            let address = |id: &u64| ((*id / 12) << 32) | (*id % 12);
            let nulls_map: RowAddrTreeMap = nulls.iter().map(address).collect();
            let a = NullableRowAddrSet::new(
                selected_left.iter().map(address).collect(),
                nulls_map.clone(),
            );
            let b = NullableRowAddrSet::new(
                selected_right.iter().map(address).collect(),
                nulls_map,
            );
            let expected = (a.selected_rows().clone() - a.null_rows())
                == (b.selected_rows().clone() - b.null_rows());
            prop_assert_eq!(a == b, expected);
            prop_assert_eq!(b == a, expected);
        }

        #[test]
        fn borrowed_rhs_matches_owned_kleene_across_fragments(
            lhs_is_block in any::<bool>(),
            rhs_is_block in any::<bool>(),
            selected_left in prop::collection::btree_set(0_u64..24, 0..24),
            selected_right in prop::collection::btree_set(0_u64..24, 0..24),
            nulls_left in prop::collection::btree_set(0_u64..24, 0..24),
            nulls_right in prop::collection::btree_set(0_u64..24, 0..24),
        ) {
            let address = |id: &u64| ((*id / 8) << 32) | (*id % 8);
            let make_mask = |is_block: bool, selected: &BTreeSet<u64>, nulls: &BTreeSet<u64>| {
                let set = NullableRowAddrSet::new(
                    selected.iter().map(address).collect(),
                    nulls.iter().map(address).collect(),
                );
                if is_block {
                    NullableRowAddrMask::BlockList(set)
                } else {
                    NullableRowAddrMask::AllowList(set)
                }
            };
            let lhs = make_mask(lhs_is_block, &selected_left, &nulls_left);
            let rhs = make_mask(rhs_is_block, &selected_right, &nulls_right);

            prop_assert_eq!(lhs.clone() & &rhs, lhs.clone() & rhs.clone());
            prop_assert_eq!(lhs.clone() | &rhs, lhs | rhs);
        }
    }
}
