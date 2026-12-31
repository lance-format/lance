// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Interval-shaped wrappers around a row-address mask returned by a
//! scalar-index expression evaluation.
//!
//! Each result describes a closed interval `[lower, upper]` in the
//! lattice of subsets:
//!
//! * `lower` — rows the index *guarantees* are in the answer.
//! * `upper` — rows that *might* be in the answer; rows outside `upper`
//!   are guaranteed not in the answer.
//!
//! The three pre-existing "shapes" map onto degenerate intervals:
//!
//! | Old variant | Interval form                          |
//! |-------------|----------------------------------------|
//! | `Exact(m)`  | `{lower: m, upper: m}`                 |
//! | `AtMost(m)` | `{lower: allow_nothing(), upper: m}`   |
//! | `AtLeast(m)`| `{lower: m, upper: all_rows()}`        |
//!
//! Use [`IndexExprResult::exact`] / [`IndexExprResult::at_most`] /
//! [`IndexExprResult::at_least`] to construct those shapes, and the
//! matching [`IndexExprResult::is_exact`] etc. predicates to inspect
//! them. Intervals that are neither (the "Refined" case — a non-empty
//! `lower` strictly inside a non-universe `upper`) arise from indices
//! that can distinguish guaranteed-match from candidate-match rows
//! within a single search (e.g. a zone map answering `IS NOT NULL`).
//!
//! The boolean algebra (`Not` / `BitAnd` / `BitOr`) is elementwise on
//! the endpoints:
//!
//! ```text
//! !{l, u}                = {!u, !l}
//! {l1, u1} & {l2, u2}    = {l1 & l2, u1 & u2}
//! {l1, u1} | {l2, u2}    = {l1 | l2, u1 | u2}
//! ```
//!
//! This works for both the post-`drop_nulls` form ([`IndexExprResult`],
//! backed by [`RowAddrMask`]) and the during-evaluation form
//! ([`NullableIndexExprResult`], backed by [`NullableRowAddrMask`]) —
//! the per-endpoint algebra already implements two-valued and SQL
//! three-valued logic correctly inside each mask type.
//!
//! Each result also carries a [`MaskDomain`] saying whether the u64s inside
//! its mask are physical row addresses or stable row ids. Both domains are
//! stored in the *same* `RowAddrMask`/`NullableRowAddrMask` container (both
//! are just u64-keyed tree maps) — there is no separate row-id-shaped result
//! type. `BitAnd`/`BitOr` require both sides to already agree on domain
//! (callers reconcile mismatched domains before combining, since doing so
//! generally requires an async index lookup that the pure boolean algebra
//! here can't perform).
//!
//! Stable row id masks are a legacy case from old indices. All newer
//! indices should produce row addresses as the result.

use std::sync::{Arc, LazyLock};

use arrow_array::{
    Array, RecordBatch, UInt8Array, UInt32Array,
    builder::BinaryBuilder,
    cast::AsArray,
    types::{UInt8Type, UInt32Type},
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use roaring::RoaringBitmap;

use lance_core::{Error, Result, deepsize::DeepSizeOf};

use crate::mask::{NullableRowAddrMask, RowAddrMask, RowSetOps};

/// Which domain the u64s inside an [`IndexExprResult`]/[`NullableIndexExprResult`]
/// mask are in: physical row addresses, or stable row ids.
///
/// See the module doc for why both domains share the same mask container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, DeepSizeOf)]
pub enum MaskDomain {
    /// The mask holds physical row addresses (`fragment_id << 32 | offset`).
    RowAddress,
    /// The mask holds stable row ids.
    RowId,
}

impl MaskDomain {
    // Both rows describe one mask. Put the tag first so even older readers
    // that take column zero directly as a Binary mask reject this layout.
    fn into_arrow(self) -> UInt8Array {
        let tag = match self {
            Self::RowId => 0,
            Self::RowAddress => 1,
        };
        UInt8Array::from(vec![tag; 2])
    }

    fn from_arrow(batch: &RecordBatch, legacy_domain: Self) -> Result<Self> {
        match batch.num_columns() {
            3 => return Ok(legacy_domain),
            4 => {}
            n => {
                return Err(Error::invalid_input(format!(
                    "Expected 3 or 4 index result columns, got {n}"
                )));
            }
        }

        let tags = batch
            .column_by_name("mask_domain")
            .and_then(|col| col.as_primitive_opt::<UInt8Type>())
            .ok_or_else(|| Error::invalid_input("Expected a UInt8 'mask_domain' column"))?;
        if tags.null_count() != 0 || tags.value(0) != tags.value(1) {
            return Err(Error::invalid_input(format!(
                "Expected two identical non-null mask_domain tags, got {tags:?}"
            )));
        }

        match tags.value(0) {
            0 => Ok(Self::RowId),
            1 => Ok(Self::RowAddress),
            tag => Err(Error::invalid_input(format!(
                "Unknown mask_domain tag {tag}"
            ))),
        }
    }
}

/// Result of an index search before NULL rows are dropped. Each endpoint
/// is a [`NullableRowAddrMask`] carrying SQL three-valued logic info.
#[derive(Debug, Clone)]
pub struct NullableIndexExprResult {
    /// Rows the index *guarantees* are TRUE.
    pub lower: NullableRowAddrMask,
    /// Rows that may be TRUE. Rows outside `upper` are guaranteed to be
    /// FALSE / NULL (and so not in a `WHERE` answer set).
    pub upper: NullableRowAddrMask,
    /// Which domain `lower`/`upper` are expressed in.
    pub domain: MaskDomain,
    // O(1) cache for is_exact(). Set by constructors and propagated
    // elementwise through the boolean algebra.
    exact: bool,
}

impl NullableIndexExprResult {
    /// Precise result — every row in `mask` is in the answer and every
    /// row outside is not. Equivalent to the old `Exact` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`] — the common case now that every
    /// builtin scalar index type produces that domain. Chain [`Self::with_domain`]
    /// for the increasingly rare row-id-domain case.
    pub fn exact(mask: NullableRowAddrMask) -> Self {
        let mask = mask.into_shared();
        Self {
            lower: mask.clone(),
            upper: mask,
            domain: MaskDomain::RowAddress,
            exact: true,
        }
    }

    /// Upper-bound-only result — rows outside `mask` are guaranteed not
    /// to match; rows inside may match and require a recheck.
    /// Equivalent to the old `AtMost` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn at_most(mask: NullableRowAddrMask) -> Self {
        Self {
            lower: NullableRowAddrMask::allow_nothing(),
            upper: mask,
            domain: MaskDomain::RowAddress,
            exact: false,
        }
    }

    /// Lower-bound-only result — rows in `mask` are guaranteed to match;
    /// rows outside may match too and require a recheck. Equivalent to
    /// the old `AtLeast` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn at_least(mask: NullableRowAddrMask) -> Self {
        Self {
            lower: mask,
            upper: NullableRowAddrMask::all_rows(),
            domain: MaskDomain::RowAddress,
            exact: false,
        }
    }

    /// Construct an interval result from lower/upper bounds.
    ///
    /// `lower` rows are guaranteed TRUE and `upper` rows may be TRUE, with
    /// NULL state preserved at both endpoints. Equal endpoints are canonicalized
    /// to [`Self::exact`] so `is_exact()` remains structural.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn new(lower: NullableRowAddrMask, upper: NullableRowAddrMask) -> Self {
        if lower == upper {
            Self::exact(lower)
        } else {
            Self {
                lower,
                upper,
                domain: MaskDomain::RowAddress,
                exact: false,
            }
        }
    }

    /// Return `self` tagged with a different domain, without touching the mask data.
    ///
    /// Use this only when the caller knows the retagging is correct (e.g. a
    /// dataset with no stable row ids, where address and id coincide) — it does
    /// not translate any values.
    pub fn with_domain(mut self, domain: MaskDomain) -> Self {
        self.domain = domain;
        self
    }

    /// True if the result is exact — the answer is precisely the lower
    /// (== upper) mask.
    ///
    /// This is a **structural** check on the canonical form produced by
    /// the constructors / algebra: an `Exact(m)` built with
    /// [`Self::exact`] holds equal masks, and elementwise `&` / `|` / `!`
    /// preserve that. It is not a semantic emptiness test — a
    /// hand-constructed `IndexExprResult` whose endpoints are
    /// representationally distinct but semantically equal (e.g.
    /// `AllowList(universe)` vs `BlockList(empty)`) will report
    /// `is_exact() == false`. All in-tree code paths construct results
    /// through the canonical builders, so this is sound in practice.
    ///
    /// The three shape predicates are not mutually exclusive — see the
    /// note on [`Self::is_at_least`] for the precedence convention.
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// Transform the endpoints, evaluating `transform` only once for an exact result.
    ///
    /// The same transformation must apply to both bounds and preserve their
    /// ordering and NULL semantics, for example when translating physical row
    /// addresses to stable row IDs. Inexact results retain both transformed
    /// bounds, becoming exact if the transformed endpoints compare equal.
    ///
    /// ```
    /// # use lance_select::{NullableIndexExprResult, NullableRowAddrMask};
    /// # async fn example() -> Result<(), std::convert::Infallible> {
    /// let result = NullableIndexExprResult::exact(NullableRowAddrMask::allow_nothing());
    /// let mapped = result.try_map(|mask| async { Ok::<_, std::convert::Infallible>(mask) }).await?;
    /// assert!(mapped.is_exact());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// This does not change `domain` — if `transform` changes which domain the
    /// mask is in (e.g. translating addresses to row ids), call [`Self::with_domain`]
    /// on the result.
    pub async fn try_map<E, F, Fut>(self, mut transform: F) -> std::result::Result<Self, E>
    where
        F: FnMut(NullableRowAddrMask) -> Fut,
        Fut: std::future::Future<Output = std::result::Result<NullableRowAddrMask, E>>,
    {
        let lower = transform(self.lower).await?;
        let domain = self.domain;
        if self.exact {
            Ok(Self::exact(lower).with_domain(domain))
        } else {
            Ok(Self::new(lower, transform(self.upper).await?).with_domain(domain))
        }
    }

    /// True if `lower` matches no rows (canonical `AllowList(∅)`) — the
    /// index gives only an upper bound on the answer.
    ///
    /// Like [`Self::is_exact`], this is a structural check on the
    /// canonical form. See that doc for the caveat.
    pub fn is_at_most(&self) -> bool {
        matches!(&self.lower, NullableRowAddrMask::AllowList(set) if set.is_empty())
    }

    /// True if `upper` covers every row (canonical `BlockList(∅)`) — the
    /// index gives only a lower bound on the answer.
    ///
    /// **Precedence convention** for consumers branching on shape: check
    /// [`Self::is_exact`] *first* (Exact-of-empty satisfies both
    /// `is_exact` and `is_at_most`; Exact-of-universe satisfies both
    /// `is_exact` and `is_at_least`); then `is_at_least`; finally treat
    /// the residual as `is_at_most` or Refined. The branches in
    /// `filtered_read::apply_index_to_fragment` follow this order.
    pub fn is_at_least(&self) -> bool {
        matches!(&self.upper, NullableRowAddrMask::BlockList(set) if set.is_empty())
    }

    /// Project NULL rows out of the result.
    ///
    /// Under a `WHERE` clause NULL is treated as FALSE, so `drop_nulls`
    /// folds NULL rows out of the answer at each endpoint.
    pub fn drop_nulls(self) -> IndexExprResult {
        if self.exact {
            let nulls = match &self.lower {
                NullableRowAddrMask::AllowList(rows) | NullableRowAddrMask::BlockList(rows) => {
                    rows.null_rows()
                }
            };
            if !nulls.is_empty() {
                return IndexExprResult::exact(self.lower.drop_nulls()).with_domain(self.domain);
            }
        }
        IndexExprResult {
            lower: self.lower.drop_nulls(),
            upper: self.upper.drop_nulls(),
            domain: self.domain,
            exact: self.exact,
        }
    }
}

impl std::ops::Not for NullableIndexExprResult {
    type Output = Self;

    fn not(self) -> Self {
        Self {
            lower: !self.upper,
            upper: !self.lower,
            domain: self.domain,
            exact: self.exact,
        }
    }
}

impl std::ops::BitAnd<Self> for NullableIndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitand(self, rhs: Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined NullableIndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower & rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower & rhs.lower,
            upper: self.upper & rhs.upper,
            domain: self.domain,
            exact: self.exact && rhs.exact,
        }
    }
}

impl std::ops::BitAnd<&Self> for NullableIndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitand(self, rhs: &Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined NullableIndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower & &rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower & &rhs.lower,
            upper: self.upper & &rhs.upper,
            domain: self.domain,
            exact: false,
        }
    }
}

impl std::ops::BitOr<Self> for NullableIndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitor(self, rhs: Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined NullableIndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower | rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower | rhs.lower,
            upper: self.upper | rhs.upper,
            domain: self.domain,
            exact: self.exact && rhs.exact,
        }
    }
}

impl std::ops::BitOr<&Self> for NullableIndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitor(self, rhs: &Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined NullableIndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower | &rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower | &rhs.lower,
            upper: self.upper | &rhs.upper,
            domain: self.domain,
            exact: false,
        }
    }
}

/// Result of an index search after NULL rows have been dropped. This is
/// what the read planner consumes.
#[derive(Debug, Clone)]
pub struct IndexExprResult {
    /// Rows the index *guarantees* are in the answer.
    pub lower: RowAddrMask,
    /// Rows that may be in the answer. Rows outside `upper` are
    /// guaranteed not in the answer.
    pub upper: RowAddrMask,
    /// Which domain `lower`/`upper` are expressed in.
    pub domain: MaskDomain,
    // O(1) cache for is_exact(). Set by constructors and propagated
    // elementwise through the boolean algebra.
    exact: bool,
}

impl IndexExprResult {
    /// Precise result — every row in `mask` is in the answer and every
    /// row outside is not. Equivalent to the old `Exact` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`] — the common case now that every
    /// builtin scalar index type produces that domain. Chain [`Self::with_domain`]
    /// for the increasingly rare row-id-domain case.
    pub fn exact(mask: RowAddrMask) -> Self {
        let mask = mask.into_shared();
        Self {
            lower: mask.clone(),
            upper: mask,
            domain: MaskDomain::RowAddress,
            exact: true,
        }
    }

    /// Upper-bound-only result. Equivalent to the old `AtMost` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn at_most(mask: RowAddrMask) -> Self {
        Self {
            lower: RowAddrMask::allow_nothing(),
            upper: mask,
            domain: MaskDomain::RowAddress,
            exact: false,
        }
    }

    /// Lower-bound-only result. Equivalent to the old `AtLeast` variant.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn at_least(mask: RowAddrMask) -> Self {
        Self {
            lower: mask,
            upper: RowAddrMask::all_rows(),
            domain: MaskDomain::RowAddress,
            exact: false,
        }
    }

    /// Construct a refined interval result — `lower` rows are guaranteed
    /// matches and `upper` rows are candidates, with `lower ⊆ upper`.
    ///
    /// Use [`Self::exact`] / [`Self::at_most`] / [`Self::at_least`] for
    /// the three degenerate shapes; this constructor is only needed when
    /// both endpoints are non-trivial.
    ///
    /// Defaults to [`MaskDomain::RowAddress`]; see [`Self::exact`].
    pub fn new(lower: RowAddrMask, upper: RowAddrMask) -> Self {
        Self {
            lower,
            upper,
            domain: MaskDomain::RowAddress,
            exact: false,
        }
    }

    /// Return `self` tagged with a different domain, without touching the mask data.
    ///
    /// Use this only when the caller knows the retagging is correct (e.g. a
    /// dataset with no stable row ids, where address and id coincide) — it does
    /// not translate any values.
    pub fn with_domain(mut self, domain: MaskDomain) -> Self {
        self.domain = domain;
        self
    }

    /// Transform the endpoints, evaluating `transform` only once for an exact result.
    ///
    /// Mirrors [`NullableIndexExprResult::try_map`] but operates on the
    /// post-`drop_nulls` [`RowAddrMask`] form. Does not change `domain` — if
    /// `transform` changes which domain the mask is in, call [`Self::with_domain`]
    /// on the result.
    pub async fn try_map<E, F, Fut>(self, mut transform: F) -> std::result::Result<Self, E>
    where
        F: FnMut(RowAddrMask) -> Fut,
        Fut: std::future::Future<Output = std::result::Result<RowAddrMask, E>>,
    {
        let lower = transform(self.lower).await?;
        let domain = self.domain;
        if self.exact {
            Ok(Self::exact(lower).with_domain(domain))
        } else {
            Ok(Self::new(lower, transform(self.upper).await?).with_domain(domain))
        }
    }

    /// True if the result is exact — the answer is precisely the lower
    /// (== upper) mask. See [`NullableIndexExprResult::is_exact`] for the
    /// structural-form caveat and the precedence convention shared with
    /// [`Self::is_at_most`] / [`Self::is_at_least`].
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    /// True if `lower` matches no rows (canonical `AllowList(∅)`) — the
    /// index gives only an upper bound on the answer. See
    /// [`NullableIndexExprResult::is_exact`] for caveats.
    pub fn is_at_most(&self) -> bool {
        matches!(&self.lower, RowAddrMask::AllowList(set) if set.is_empty())
    }

    /// True if `upper` covers every row (canonical `BlockList(∅)`) — the
    /// index gives only a lower bound on the answer. See
    /// [`NullableIndexExprResult::is_at_least`] for the precedence
    /// convention consumers should follow.
    pub fn is_at_least(&self) -> bool {
        matches!(&self.upper, RowAddrMask::BlockList(set) if set.is_empty())
    }
}

impl std::ops::Not for IndexExprResult {
    type Output = Self;

    fn not(self) -> Self {
        Self {
            lower: !self.upper,
            upper: !self.lower,
            domain: self.domain,
            exact: self.exact,
        }
    }
}

impl std::ops::BitAnd<Self> for IndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitand(self, rhs: Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined IndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower & rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower & rhs.lower,
            upper: self.upper & rhs.upper,
            domain: self.domain,
            exact: self.exact && rhs.exact,
        }
    }
}

impl std::ops::BitOr<Self> for IndexExprResult {
    type Output = Self;

    /// # Panics (debug only)
    /// If `self` and `rhs` are in different domains. Callers must reconcile
    /// domains (see the module doc) before combining.
    fn bitor(self, rhs: Self) -> Self {
        debug_assert_eq!(
            self.domain, rhs.domain,
            "combined IndexExprResult masks with mismatched domains — \
             caller must reconcile domains first"
        );
        if self.exact && rhs.exact {
            return Self::exact(self.lower | rhs.lower).with_domain(self.domain);
        }
        Self {
            lower: self.lower | rhs.lower,
            upper: self.upper | rhs.upper,
            domain: self.domain,
            exact: self.exact && rhs.exact,
        }
    }
}

static TWO_MASK_RESULT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("mask_domain", DataType::UInt8, false),
        Field::new("lower", DataType::Binary, true),
        Field::new("upper", DataType::Binary, true),
        Field::new("fragments_covered", DataType::Binary, true),
    ]))
});

static THREE_VARIANT_RESULT_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(Schema::new(vec![
        Field::new("mask_domain", DataType::UInt8, false),
        Field::new("result".to_string(), DataType::Binary, true),
        Field::new("discriminant".to_string(), DataType::UInt32, true),
        Field::new("fragments_covered".to_string(), DataType::Binary, true),
    ]))
});

/// Both layouts prefix the mask and fragment coverage with a non-null
/// `mask_domain` column. Its two rows agree: 0 for stable row IDs, 1 for
/// physical addresses. Upgrade readers before sending tagged batches.
/// Readers expecting three columns reject them.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexExprResultWireFormat {
    ThreeVariant, // A legacy format that used AtMost/AtLeast/Exact variants
    #[default]
    TwoMask, // The two-mask format with upper and lower
}

impl IndexExprResultWireFormat {
    pub fn schema(&self) -> &SchemaRef {
        match self {
            Self::ThreeVariant => &THREE_VARIANT_RESULT_SCHEMA,
            Self::TwoMask => &TWO_MASK_RESULT_SCHEMA,
        }
    }

    /// Recognize both the tagged schema and its three-column predecessor.
    ///
    /// ```
    /// use lance_select::result::IndexExprResultWireFormat;
    /// let format = IndexExprResultWireFormat::TwoMask;
    /// assert!(format.matches_schema(format.schema()));
    /// ```
    pub fn matches_schema(&self, schema: &Schema) -> bool {
        let fields = self.schema().fields();
        schema.fields() == fields || schema.fields().as_ref() == &fields[1..]
    }
}

impl IndexExprResult {
    /// Encode both bounds, omitting the duplicate upper mask for an exact result.
    #[tracing::instrument(skip_all)]
    fn serialize_standard(&self, fragments_covered: &RoaringBitmap) -> Result<RecordBatch> {
        let lower_arr = self.lower.into_arrow()?;
        let upper_arr = if self.is_exact() {
            let mut b = BinaryBuilder::new();
            b.append_null();
            b.append_null();
            b.finish()
        } else {
            self.upper.into_arrow()?
        };
        let mut frags_builder = BinaryBuilder::new();
        let mut frags_bytes = Vec::with_capacity(fragments_covered.serialized_size());
        fragments_covered.serialize_into(&mut frags_bytes)?;
        frags_builder.append_value(frags_bytes);
        frags_builder.append_null();
        Ok(RecordBatch::try_new(
            TWO_MASK_RESULT_SCHEMA.clone(),
            vec![
                Arc::new(self.domain.into_arrow()),
                Arc::new(lower_arr),
                Arc::new(upper_arr),
                Arc::new(frags_builder.finish()) as Arc<dyn Array>,
            ],
        )?)
    }

    /// Serialize into the legacy three-variant record-batch layout.
    ///
    /// Refined intervals (a non-empty `lower` strictly inside a non-universe `upper`)
    /// cannot be represented in the legacy encoding and are degraded to `AtMost(upper)`.
    fn serialize_three_variant(&self, fragments_covered: &RoaringBitmap) -> Result<RecordBatch> {
        let (mask, discriminant) = if self.is_exact() {
            (&self.lower, 0u32)
        } else if self.is_at_most() {
            (&self.upper, 1)
        } else if self.is_at_least() {
            (&self.lower, 2)
        } else {
            tracing::warn!(
                "Legacy serialization of refined index-expr result: degrading to AtMost(upper); \
                 answer will remain correct but query will be more expensive"
            );
            (&self.upper, 1)
        };
        let mask_arr = mask.into_arrow()?;
        let discriminant_arr =
            Arc::new(UInt32Array::from(vec![discriminant, discriminant])) as Arc<dyn Array>;
        let mut frags_builder = BinaryBuilder::new();
        let mut frags_bytes = Vec::with_capacity(fragments_covered.serialized_size());
        fragments_covered.serialize_into(&mut frags_bytes)?;
        frags_builder.append_value(frags_bytes);
        frags_builder.append_null();
        Ok(RecordBatch::try_new(
            THREE_VARIANT_RESULT_SCHEMA.clone(),
            vec![
                Arc::new(self.domain.into_arrow()),
                Arc::new(mask_arr),
                discriminant_arr,
                Arc::new(frags_builder.finish()) as Arc<dyn Array>,
            ],
        )?)
    }

    pub fn serialize(
        &self,
        fragments_covered: &RoaringBitmap,
        format: IndexExprResultWireFormat,
    ) -> Result<RecordBatch> {
        match format {
            IndexExprResultWireFormat::ThreeVariant => {
                self.serialize_three_variant(fragments_covered)
            }
            IndexExprResultWireFormat::TwoMask => self.serialize_standard(fragments_covered),
        }
    }

    /// Deserialize from a record batch produced by [`Self::serialize`].
    ///
    /// Untagged scalar results default to physical addresses, as in Lance 15.
    /// For earlier producers, see [`Self::deserialize_with_legacy_domain`].
    pub fn deserialize(batch: &RecordBatch) -> Result<(Self, RoaringBitmap)> {
        Self::deserialize_with_legacy_domain(batch, MaskDomain::RowAddress)
    }

    /// Decode a result, using `legacy_domain` only if the producer sent no tag.
    /// Lance 14 scalar results on stable-ID datasets use row IDs, as do
    /// prefilter unions. Lance 15 scalar results use physical addresses.
    /// The untagged layouts are identical. A remote executor must know which
    /// producer sent the batch. For a Lance 14 scalar result, restore the tag
    /// before passing the batch to a plan that expects addresses by default.
    ///
    /// ```
    /// # use arrow_array::RecordBatch;
    /// # use lance_select::{IndexExprResult, MaskDomain, result::IndexExprResultWireFormat};
    /// # fn adapt(batch: &RecordBatch, format: IndexExprResultWireFormat) -> lance_core::Result<RecordBatch> {
    /// let (result, coverage) =
    ///     IndexExprResult::deserialize_with_legacy_domain(batch, MaskDomain::RowId)?;
    /// result.serialize(&coverage, format)
    /// # }
    /// ```
    pub fn deserialize_with_legacy_domain(
        batch: &RecordBatch,
        legacy_domain: MaskDomain,
    ) -> Result<(Self, RoaringBitmap)> {
        if batch.num_rows() != 2 {
            return Err(Error::invalid_input_source(
                format!(
                    "Expected a batch with exactly 2 rows but there are {} rows",
                    batch.num_rows()
                )
                .into(),
            ));
        }
        let domain = MaskDomain::from_arrow(batch, legacy_domain)?;
        let binary = |name: &str| {
            let col = batch.column_by_name(name).ok_or_else(|| {
                Error::invalid_input(format!("Missing index result column '{name}'"))
            })?;
            col.as_binary_opt::<i32>().ok_or_else(|| {
                Error::invalid_input(format!(
                    "Expected a Binary '{name}' column but found {}",
                    col.data_type()
                ))
            })
        };

        let index_result = if batch.column_by_name("lower").is_some() {
            let lower = RowAddrMask::from_arrow(binary("lower")?)?;
            let upper_col = binary("upper")?;
            if upper_col.is_null(0) && upper_col.is_null(1) {
                // Null upper column is the serialized form of an exact result.
                Self::exact(lower)
            } else {
                Self::new(lower, RowAddrMask::from_arrow(upper_col)?)
            }
        } else {
            let row_addr_mask = RowAddrMask::from_arrow(binary("result")?)?;
            let match_type_col = batch
                .column_by_name("discriminant")
                .and_then(|col| col.as_primitive_opt::<UInt32Type>())
                .ok_or_else(|| Error::invalid_input("Expected a UInt32 'discriminant' column"))?;
            if match_type_col.is_null(0) {
                return Err(Error::invalid_input_source(
                    "the discriminant of a serialized index result must not be null".into(),
                ));
            }
            let match_type = match_type_col.value(0);
            if match_type == 0 {
                Self::exact(row_addr_mask)
            } else if match_type == 1 {
                Self::at_most(row_addr_mask)
            } else if match_type == 2 {
                Self::at_least(row_addr_mask)
            } else {
                return Err(Error::internal(format!(
                    "Unexpected match type: {match_type}"
                )));
            }
        };

        let frags_col = binary("fragments_covered")?;
        if frags_col.is_null(0) {
            return Err(Error::invalid_input_source(
                "the fragments_covered column of a serialized index result must not be null".into(),
            ));
        }
        let fragments = RoaringBitmap::deserialize_from(frags_col.value(0))?;

        Ok((index_result.with_domain(domain), fragments))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    use rstest::rstest;

    use super::*;
    use crate::{NullableRowAddrSet, RowAddrTreeMap};

    fn allow(rows: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter(rows.iter().copied()),
            RowAddrTreeMap::new(),
        ))
    }

    #[test]
    fn exact_algebra_preserves_nulls_bounds_and_domains() {
        for domain in [MaskDomain::RowAddress, MaskDomain::RowId] {
            for left_blocked in [false, true] {
                for right_blocked in [false, true] {
                    let make = |rows, nulls, blocked| {
                        let set = NullableRowAddrSet::new(
                            RowAddrTreeMap::from_iter(rows),
                            RowAddrTreeMap::from_iter(nulls),
                        );
                        if blocked {
                            NullableRowAddrMask::BlockList(set)
                        } else {
                            NullableRowAddrMask::AllowList(set)
                        }
                    };
                    let left = make(vec![0, 1, 1 << 32], vec![1, 2], left_blocked);
                    let right = make(vec![1, 2, 1 << 32], vec![0, 2], right_blocked);
                    let lhs = NullableIndexExprResult::exact(left.clone()).with_domain(domain);
                    let rhs = NullableIndexExprResult::exact(right.clone()).with_domain(domain);
                    for (result, expected) in [
                        (lhs.clone() & rhs.clone(), left.clone() & right.clone()),
                        (lhs | rhs, left.clone() | right.clone()),
                    ] {
                        assert!(result.is_exact());
                        assert_eq!(result.domain, domain);
                        assert_eq!(result.lower, expected);
                        assert_eq!(result.upper, expected);
                        let dropped = result.drop_nulls();
                        let expected = expected.drop_nulls();
                        assert!(dropped.is_exact());
                        assert_eq!(dropped.domain, domain);
                        assert_eq!(dropped.lower, expected);
                        assert_eq!(dropped.upper, expected);
                    }
                    let lhs = IndexExprResult::exact(left.drop_nulls()).with_domain(domain);
                    let rhs = IndexExprResult::exact(right.drop_nulls()).with_domain(domain);
                    for result in [lhs.clone() & rhs.clone(), lhs | rhs] {
                        assert!(result.is_exact());
                        assert_eq!(result.domain, domain);
                        assert_eq!(result.lower, result.upper);
                    }
                }
            }
        }
    }

    #[test]
    fn nullable_index_expr_result_new_canonicalizes_exact() {
        let lower = allow(&[1, 2]);
        let result = NullableIndexExprResult::new(lower.clone(), lower.clone());

        assert!(result.is_exact());
        assert_eq!(result.lower, lower);
        assert_eq!(result.upper, lower);
    }

    #[test]
    fn nullable_index_expr_result_new_preserves_interval() {
        let lower = allow(&[1, 2]);
        let upper = allow(&[1, 2, 3]);
        let result = NullableIndexExprResult::new(lower.clone(), upper.clone());

        assert!(!result.is_exact());
        assert_eq!(result.lower, lower);
        assert_eq!(result.upper, upper);
    }

    #[test]
    fn nullable_mapping_preserves_bounds_and_counts_endpoint_work() {
        let exact = NullableIndexExprResult::exact(allow(&[1, 2]));
        let interval = NullableIndexExprResult::new(allow(&[1]), allow(&[1, 2]));
        let calls = Cell::new(0);
        let transform = |mask| {
            calls.set(calls.get() + 1);
            std::future::ready(Ok::<_, ()>(mask))
        };
        let mut context = Context::from_waker(Waker::noop());
        let Poll::Ready(Ok(mapped)) = pin!(exact.try_map(transform)).poll(&mut context) else {
            panic!("ready transform must complete");
        };
        assert!(mapped.is_exact());
        assert_eq!(mapped.lower, allow(&[1, 2]));
        assert_eq!(calls.get(), 1);

        calls.set(0);
        let Poll::Ready(Ok(mapped)) = pin!(interval.try_map(transform)).poll(&mut context) else {
            panic!("ready transform must complete");
        };
        assert!(!mapped.is_exact());
        assert_eq!(mapped.lower, allow(&[1]));
        assert_eq!(mapped.upper, allow(&[1, 2]));
        assert_eq!(calls.get(), 2);

        // Restricting an interval may collapse its bounds. Do not keep a stale
        // inexact marker merely because the input was inexact.
        let interval = NullableIndexExprResult::new(allow(&[1]), allow(&[1, 2]));
        let Poll::Ready(Ok(mapped)) =
            pin!(interval.try_map(|_| { std::future::ready(Ok::<_, ()>(allow(&[1]))) }))
                .poll(&mut context)
        else {
            panic!("ready transform must complete");
        };
        assert!(mapped.is_exact());
    }

    fn allow_with_nulls(rows: &[u64], nulls: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter(rows.iter().copied()),
            RowAddrTreeMap::from_iter(nulls.iter().copied()),
        ))
    }

    fn block_with_nulls(rows: &[u64], nulls: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::BlockList(NullableRowAddrSet::new(
            RowAddrTreeMap::from_iter(rows.iter().copied()),
            RowAddrTreeMap::from_iter(nulls.iter().copied()),
        ))
    }

    fn all_result_variants(with_nulls: bool) -> Vec<NullableIndexExprResult> {
        // Include a NULL row present only in `nulls` (6) as well as one in both `selected` and `nulls` (5).
        let nulls: &[u64] = if with_nulls { &[5, 6] } else { &[] };
        let allow_lo = allow_with_nulls(&[1, 5], nulls);
        let allow_hi = allow_with_nulls(&[1, 2, 5], nulls);
        let block_lo = block_with_nulls(&[2, 3, 5], nulls);
        let block_hi = block_with_nulls(&[3, 5], nulls);

        vec![
            NullableIndexExprResult::exact(allow_lo.clone()),
            NullableIndexExprResult::at_most(allow_hi.clone()),
            NullableIndexExprResult::at_least(allow_lo.clone()),
            NullableIndexExprResult::new(allow_lo, allow_hi),
            NullableIndexExprResult::exact(block_hi.clone()),
            NullableIndexExprResult::at_most(block_hi.clone()),
            NullableIndexExprResult::at_least(block_lo.clone()),
            NullableIndexExprResult::new(block_lo, block_hi),
        ]
    }

    #[test]
    fn nullable_index_expr_result_borrowed_ops_match_owned_across_all_shapes() {
        let base_variants = [all_result_variants(false), all_result_variants(true)].concat();

        for domain in [MaskDomain::RowAddress, MaskDomain::RowId] {
            let variants: Vec<_> = base_variants
                .iter()
                .cloned()
                .map(|v| v.with_domain(domain))
                .collect();
            for lhs in &variants {
                for rhs in &variants {
                    let owned_and = lhs.clone() & rhs.clone();
                    let borrowed_and = lhs.clone() & rhs;
                    assert_eq!(borrowed_and.domain, owned_and.domain);
                    assert_eq!(borrowed_and.domain, domain);
                    assert_eq!(borrowed_and.lower, owned_and.lower);
                    assert_eq!(borrowed_and.upper, owned_and.upper);
                    assert_eq!(borrowed_and.is_exact(), owned_and.is_exact());
                    assert_eq!(borrowed_and.is_exact(), lhs.is_exact() && rhs.is_exact());
                    if borrowed_and.is_exact() {
                        assert_eq!(borrowed_and.lower, borrowed_and.upper);
                    }

                    let owned_or = lhs.clone() | rhs.clone();
                    let borrowed_or = lhs.clone() | rhs;
                    assert_eq!(borrowed_or.domain, owned_or.domain);
                    assert_eq!(borrowed_or.domain, domain);
                    assert_eq!(borrowed_or.lower, owned_or.lower);
                    assert_eq!(borrowed_or.upper, owned_or.upper);
                    assert_eq!(borrowed_or.is_exact(), owned_or.is_exact());
                    assert_eq!(borrowed_or.is_exact(), lhs.is_exact() && rhs.is_exact());
                    if borrowed_or.is_exact() {
                        assert_eq!(borrowed_or.lower, borrowed_or.upper);
                    }
                }
            }
        }
    }

    #[rstest]
    #[case::two_mask(IndexExprResultWireFormat::TwoMask)]
    #[case::three_variant(IndexExprResultWireFormat::ThreeVariant)]
    fn wire_round_trip_preserves_domain(
        #[case] format: IndexExprResultWireFormat,
        #[values(MaskDomain::RowId, MaskDomain::RowAddress)] domain: MaskDomain,
    ) {
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1, 2]));
        let fragments = RoaringBitmap::from_iter([0, 7]);
        let result = IndexExprResult::exact(mask).with_domain(domain);

        let batch = result.serialize(&fragments, format).unwrap();
        let (decoded, covered) = IndexExprResult::deserialize(&batch).unwrap();

        assert_eq!(decoded.domain, domain);
        assert_eq!(decoded.lower, result.lower);
        assert_eq!(decoded.upper, result.upper);
        assert!(decoded.is_exact());
        assert_eq!(covered, fragments);
    }

    #[rstest]
    #[case::two_mask(IndexExprResultWireFormat::TwoMask)]
    #[case::three_variant(IndexExprResultWireFormat::ThreeVariant)]
    fn only_untagged_results_use_the_producer_domain(#[case] format: IndexExprResultWireFormat) {
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([3]));
        let fragments = RoaringBitmap::from_iter([1]);
        let tagged = IndexExprResult::at_most(mask.clone())
            .serialize(&fragments, format)
            .unwrap();

        // The last three columns are the complete Lance 14 and 15 layout.
        let legacy = tagged.project(&[1, 2, 3]).unwrap();
        assert!(format.matches_schema(legacy.schema_ref()));
        let (result, covered) = IndexExprResult::deserialize(&legacy).unwrap();
        assert_eq!(result.domain, MaskDomain::RowAddress);
        assert_eq!(result.upper, mask);
        assert_eq!(covered, fragments);

        let (result, _) =
            IndexExprResult::deserialize_with_legacy_domain(&legacy, MaskDomain::RowId).unwrap();
        assert_eq!(result.domain, MaskDomain::RowId);
        assert_eq!(result.upper, mask);

        let (result, _) =
            IndexExprResult::deserialize_with_legacy_domain(&tagged, MaskDomain::RowId).unwrap();
        assert_eq!(result.domain, MaskDomain::RowAddress);
    }

    #[rstest]
    #[case::unknown([Some(2), Some(2)], "Unknown mask_domain tag 2")]
    #[case::conflicting([Some(0), Some(1)], "identical non-null")]
    #[case::missing([None, Some(1)], "identical non-null")]
    fn rejects_invalid_domain(#[case] tags: [Option<u8>; 2], #[case] message: &str) {
        let batch = IndexExprResult::exact(RowAddrMask::all_rows())
            .serialize(&RoaringBitmap::new(), IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let invalid = RecordBatch::try_from_iter([
            (
                "mask_domain",
                Arc::new(UInt8Array::from(tags.to_vec())) as Arc<dyn Array>,
            ),
            ("lower", batch["lower"].clone()),
            ("upper", batch["upper"].clone()),
            ("fragments_covered", batch["fragments_covered"].clone()),
        ])
        .unwrap();

        let error = IndexExprResult::deserialize(&invalid).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn wire_round_trip_rejects_wrong_column_types() {
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1, 2]));
        let result = IndexExprResult::exact(mask);
        let fragments = RoaringBitmap::from_iter([0_u32]);

        let batch = result
            .serialize(&fragments, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let (decoded, covered) = IndexExprResult::deserialize(&batch).unwrap();
        assert!(decoded.is_exact());
        assert_eq!(covered, fragments);

        let schema = Arc::new(Schema::new(vec![
            Field::new("lower", DataType::Utf8, true),
            Field::new("upper", DataType::Utf8, true),
            Field::new("fragments_covered", DataType::Utf8, true),
        ]));
        let wrong_types = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["a", "b"])),
                Arc::new(arrow_array::StringArray::from(vec!["c", "d"])),
                Arc::new(arrow_array::StringArray::from(vec!["e", "f"])),
            ],
        )
        .unwrap();

        let error = IndexExprResult::deserialize(&wrong_types).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("Binary 'lower' column"),
            "{error}"
        );
    }

    #[test]
    fn wire_round_trip_rejects_null_discriminant_and_fragments() {
        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1]));
        let result = IndexExprResult::exact(mask);
        let fragments = RoaringBitmap::from_iter([0_u32]);
        let standard = result
            .serialize(&fragments, IndexExprResultWireFormat::TwoMask)
            .unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("result", DataType::Binary, true),
            Field::new("discriminant", DataType::UInt32, true),
            Field::new("fragments_covered", DataType::Binary, true),
        ]));
        let null_discriminant = RecordBatch::try_new(
            schema.clone(),
            vec![
                standard["lower"].clone(),
                Arc::new(UInt32Array::from(vec![None::<u32>, None])),
                standard["fragments_covered"].clone(),
            ],
        )
        .unwrap();
        let error = IndexExprResult::deserialize(&null_discriminant).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("must not be null"), "{error}");

        let null_fragments = RecordBatch::try_new(
            schema,
            vec![
                standard["lower"].clone(),
                Arc::new(UInt32Array::from(vec![0_u32, 0])),
                Arc::new(arrow_array::BinaryArray::from(vec![None::<&[u8]>, None]))
                    as Arc<dyn Array>,
            ],
        )
        .unwrap();
        let error = IndexExprResult::deserialize(&null_fragments).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("must not be null"), "{error}");
    }
}
