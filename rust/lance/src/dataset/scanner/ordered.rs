// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use arrow_schema::SortOptions;
use datafusion::catalog::Session;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr, expressions::Column};
use lance_core::ROW_ADDR;
use lance_core::datatypes::OnMissing;
use lance_file::version::ConcreteFileVersion;
use lance_index::scalar::AnyQuery;
use lance_index::scalar::expression::ScalarIndexExpr;
use lance_index::scalar::registry::IndexOrderingCapability;
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;

use super::{ColumnOrdering, FilterPlan, Scanner};
use crate::Error;
use crate::index::DatasetIndexExt;
use crate::index::provenance::OrderedCoverageVerifier;
use crate::index::scalar::{IndexDetails, fetch_index_details};
use crate::index::scalar_logical::load_named_scalar_segments;
use crate::io::exec::ordered_index_scan::OrderedIndexScanExec;
use crate::io::exec::{FilterPlan as ExprFilterPlan, LanceFilterExec, Planner, project};

// Limit threshold under `OrderedIndexMode::Auto` for non-covering ordered scans so very
// large limits on wide projections continue to use sequential scan + `SortExec` instead
// of hundreds of thousands of random row-address takes.
pub(super) const MAX_NON_COVERING_ORDERED_SCAN_LIMIT: usize = 10_000;

/// Why a scan that orders by a column sorts its rows instead of reading an
/// index on that column in key order.
///
/// With [`OrderedIndexMode::Required`], planning fails with an
/// [`Error::InvalidInput`] whose source is this value.
/// [`Scanner::explain_plan`] with `verbose` prints it after the plan under
/// [`OrderedIndexMode::Auto`] and [`OrderedIndexMode::Off`]. Under `Required`,
/// `explain_plan` fails with the same error that planning does.
#[derive(Debug)]
#[non_exhaustive]
pub enum OrderedIndexDecline {
    /// The scan orders by multiple columns and its mode only supports one.
    MultipleOrderKeys { columns: Vec<String> },
    /// The scan setting in `option`, `ordered_index=off` or
    /// `use_scalar_index=false`, turns off ordered index reads.
    Disabled {
        column: String,
        option: &'static str,
    },
    /// The order column is not a top-level field, such as a field of a struct.
    NotPlainColumn { column: String },
    /// The scan runs a vector, full-text, or MinHash search.
    UnsupportedSearch {
        column: String,
        search: &'static str,
    },
    /// No index on the column can be read in key order. When the filter is an
    /// exact search of one index on the column, only that index counts.
    NoIndex { column: String },
    /// Every index on the column that could serve the read is named in
    /// [`Scanner::with_ignored_scalar_indices`]. `indices` lists them.
    IgnoredIndices {
        column: String,
        indices: Vec<String>,
    },
    /// The scan has no limit.
    NoLimit { column: String },
    /// The dataset or the scan has a property, described by `reason`, that
    /// the ordered read does not handle.
    UnsupportedScan {
        column: String,
        reason: Cow<'static, str>,
    },
    /// `filter` would have to run after the read, so the read could not stop
    /// at the limit.
    ResidualFilter {
        column: String,
        filter: Cow<'static, str>,
    },
    /// The index covers `indexed_fragments` of the dataset's `fragments`
    /// fragments. `indexed_fragments` is `None` when a segment of the index
    /// records no fragment coverage, so the count is unknown.
    PartialCoverage {
        column: String,
        index: String,
        indexed_fragments: Option<usize>,
        fragments: usize,
    },
    /// `source` stopped the read. With an `index`, that index failed to open
    /// or rejected a read in key order. Without one, the dataset's indices
    /// failed to load.
    UnreadableIndex {
        column: String,
        index: Option<String>,
        source: Box<Error>,
    },
}

impl OrderedIndexDecline {
    fn unreadable(column: &str, index: Option<&str>, source: Error) -> Self {
        // The sort never needed the index, so an index that fails to open
        // must not fail the scan unless it requires the ordered read.
        if !matches!(source, Error::NotSupported { .. }) {
            log::warn!("sorting instead of reading the index on '{column}' in order: {source}");
        }
        Self::UnreadableIndex {
            column: column.to_owned(),
            index: index.map(str::to_owned),
            source: Box::new(source),
        }
    }
}

impl fmt::Display for OrderedIndexDecline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OrderedIndexScan declined: ")?;
        match self {
            Self::MultipleOrderKeys { columns } => write!(
                f,
                "the scan orders by {} columns ({}), and an ordered index read serves one",
                columns.len(),
                columns.join(", ")
            ),
            Self::Disabled { column, option } => write!(
                f,
                "{option} turns off ordered index reads for column '{column}'"
            ),
            Self::NotPlainColumn { column } => {
                write!(f, "order column '{column}' is not a top-level field")
            }
            Self::UnsupportedSearch { column, search } => write!(
                f,
                "the scan runs a {search}, which an ordered index read of column '{column}' \
                 cannot serve"
            ),
            Self::NoIndex { column } => write!(
                f,
                "column '{column}' has no ordered index that this scan can read"
            ),
            Self::IgnoredIndices { column, indices } => write!(
                f,
                "every ordered index on column '{column}' is ignored by the scan: '{}'",
                indices.join("', '")
            ),
            Self::NoLimit { column } => write!(
                f,
                "the scan has no limit, so an ordered index read of column '{column}' could not \
                 stop early"
            ),
            Self::UnsupportedScan { column, reason } => write!(
                f,
                "column '{column}' cannot be read in key order from an index because {reason}"
            ),
            Self::ResidualFilter { column, filter } => write!(
                f,
                "{filter} is not one exact search of an index on column '{column}', so an \
                 ordered read cannot apply it before the limit"
            ),
            Self::PartialCoverage {
                column,
                index,
                indexed_fragments: Some(indexed_fragments),
                fragments,
            } => write!(
                f,
                "index '{index}' on column '{column}' covers {indexed_fragments} of the \
                 dataset's {fragments} fragments"
            ),
            Self::PartialCoverage {
                column,
                index,
                indexed_fragments: None,
                fragments,
            } => write!(
                f,
                "index '{index}' on column '{column}' has a segment that records no fragment \
                 coverage, so it cannot prove that it covers the dataset's {fragments} fragments"
            ),
            Self::UnreadableIndex {
                column,
                index: Some(index),
                source,
            } => write!(
                f,
                "index '{index}' on column '{column}' cannot be read in key order: {source}"
            ),
            Self::UnreadableIndex {
                column,
                index: None,
                source,
            } => write!(
                f,
                "the dataset's indices failed to load to read column '{column}' in key order: \
                 {source}"
            ),
        }
    }
}

impl std::error::Error for OrderedIndexDecline {}

/// Whether a scan may read a B-tree index in key order to serve `order_by`.
///
/// Parse a mode from its name with [`str::parse`], ignoring ASCII case.
///
/// ```
/// # use lance::dataset::scanner::OrderedIndexMode;
/// # use lance::Result;
/// # fn test() -> Result<()> {
/// assert_eq!("off".parse::<OrderedIndexMode>()?, OrderedIndexMode::Off);
/// assert_eq!(OrderedIndexMode::default(), OrderedIndexMode::Auto);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OrderedIndexMode {
    /// Always sort.
    Off,
    /// Read the index in key order when it can serve the ordering. Sort instead
    /// when the ordered path is ineligible or a filter selects only a few rows.
    /// Limited scans may use the index for the first of several sort keys.
    #[default]
    Auto,
    /// Force the ordered index path and fail planning with
    /// [`Error::InvalidInput`] when the scan cannot use it. For a limited scan
    /// with multiple sort keys, this also allows reading a fully covered
    /// first key in order and sorting equal-key rows by the remaining keys.
    Required,
}

impl OrderedIndexMode {
    const ALL: [Self; 3] = [Self::Off, Self::Auto, Self::Required];

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Required => "required",
        }
    }
}

impl fmt::Display for OrderedIndexMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for OrderedIndexMode {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.name().eq_ignore_ascii_case(name))
            .ok_or_else(|| {
                let accepted = Self::ALL.map(Self::name).join(", ");
                Error::invalid_input(format!(
                    "unknown ordered_index mode '{name}', expected one of: {accepted}"
                ))
            })
    }
}

pub(super) struct OrderedRead {
    pub(super) plan: Arc<dyn ExecutionPlan>,
    /// The final sort must apply this fetch after comparing all ordering keys.
    pub(super) prefix_fetch: Option<usize>,
}

enum OrderedReadKind {
    Bounded,
    Prefix,
    Cursor,
}

impl Scanner {
    /// Set whether to read a B-tree index in key order to serve `order_by`.
    ///
    /// With [`OrderedIndexMode::Auto`], the default, a scan with a limit that
    /// orders by one column with a B-tree index reads that index in key order
    /// and stops after `offset + limit` live rows, instead of sorting every
    /// row. When an exact scalar index filter selects only a few rows, `Auto`
    /// can take and sort those rows without scanning the ordering index. Ordinary
    /// top-k scans can merge sorted rows from fragments outside the index coverage.
    /// On tables with stable row IDs, this path requires an unfiltered limit scan
    /// and full coverage by row-address index segments whose build inputs can be verified.
    /// An index named in [`Self::with_ignored_scalar_indices`] never serves the read.
    /// [`OrderedIndexMode::Off`] always sorts. [`OrderedIndexMode::Required`]
    /// skips the sparse take path and fails planning with [`Error::InvalidInput`]
    /// when the scan cannot serve `order_by` from an index.
    /// On a table without stable row IDs, a limited scan with multiple sort keys
    /// can use a fully covered index for the first key. Top-K sorts by all keys
    /// and can stop once the first key passes the page boundary. `Auto` uses this
    /// path for unfiltered scans when the number of candidates to take appears
    /// small relative to the dataset.
    /// The error's source is the [`OrderedIndexDecline`] that says why. Under
    /// `Auto` and `Off`, [`Self::explain_plan`] with `verbose` prints the same
    /// reason after the plan. Under `Required`, `explain_plan` fails with the
    /// same error that planning does. A scan without `order_by` is not
    /// affected. Other uses of scalar indices are not affected.
    ///
    /// ```
    /// # use lance::dataset::scanner::{ColumnOrdering, OrderedIndexMode};
    /// # use lance::{Dataset, Result};
    /// # async fn test(dataset: &Dataset) -> Result<()> {
    /// let mut scan = dataset.scan();
    /// scan.order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".to_string())]))?
    ///     .limit(Some(10), None)?
    ///     .ordered_index(OrderedIndexMode::Required);
    /// let newest_ten = scan.try_into_batch().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn ordered_index(&mut self, mode: OrderedIndexMode) -> &mut Self {
        self.ordered_index = mode;
        self
    }

    pub(super) async fn try_ordered_read(
        &self,
        ordering: &[ColumnOrdering],
        filter_plan: &mut FilterPlan,
        session: Option<&dyn Session>,
    ) -> Result<OrderedRead, OrderedIndexDecline> {
        let kind = if ordering.len() > 1 && self.ordered_index != OrderedIndexMode::Off {
            OrderedReadKind::Prefix
        } else {
            OrderedReadKind::Bounded
        };
        self.try_ordered_read_impl(ordering, filter_plan, session, kind, None)
            .await
    }

    /// Build a key-ordered B-tree scan WITHOUT an inner `with_fetch` cap, with an
    /// optional orthogonal `resume_after` bound, so [`EqualKeyTieSortExec`] can
    /// sort complete equal-key runs across pages and segments before the first
    /// irreversible fetch.
    pub(super) async fn try_ordered_read_unbounded(
        &self,
        ordering: &[ColumnOrdering],
        filter_plan: &mut FilterPlan,
        resume_after: Option<datafusion::common::ScalarValue>,
    ) -> Result<Arc<dyn ExecutionPlan>, OrderedIndexDecline> {
        Ok(self
            .try_ordered_read_impl(
                ordering,
                filter_plan,
                None,
                OrderedReadKind::Cursor,
                resume_after,
            )
            .await?
            .plan)
    }

    async fn try_ordered_read_impl(
        &self,
        orderings: &[ColumnOrdering],
        filter_plan: &mut FilterPlan,
        session: Option<&dyn Session>,
        kind: OrderedReadKind,
        resume_after: Option<datafusion::common::ScalarValue>,
    ) -> Result<OrderedRead, OrderedIndexDecline> {
        let stable_row_ids = self.dataset.manifest().uses_stable_row_ids();
        let ordering = match orderings {
            [ordering] => ordering,
            // Stable-row-ID verification is scoped to bounded single-key reads.
            [ordering, ..] if matches!(kind, OrderedReadKind::Prefix) && !stable_row_ids => {
                ordering
            }
            _ => {
                return Err(OrderedIndexDecline::MultipleOrderKeys {
                    columns: orderings
                        .iter()
                        .map(|ordering| ordering.column_name.clone())
                        .collect(),
                });
            }
        };
        let column = &ordering.column_name;
        let disabled_by = if self.ordered_index == OrderedIndexMode::Off {
            Some("ordered_index=off")
        } else if !self.use_scalar_index {
            Some("use_scalar_index=false")
        } else {
            None
        };
        if let Some(option) = disabled_by {
            return Err(OrderedIndexDecline::Disabled {
                column: column.clone(),
                option,
            });
        }
        let search = if self.nearest.is_some() {
            Some("vector search")
        } else if self.full_text_query.is_some() {
            Some("full-text search")
        } else if self.minhash_query.is_some() {
            Some("MinHash search")
        } else {
            None
        };
        if let Some(search) = search {
            return Err(OrderedIndexDecline::UnsupportedSearch {
                column: column.clone(),
                search,
            });
        }
        let schema = self.dataset.schema();
        let Some(field) = schema.fields.iter().find(|field| &field.name == column) else {
            return Err(OrderedIndexDecline::NotPlainColumn {
                column: column.clone(),
            });
        };
        let (fetch, prefix_fetch) = match kind {
            OrderedReadKind::Bounded => (Some(self.ordered_fetch(column)?), None),
            OrderedReadKind::Prefix => (None, Some(self.ordered_fetch(column)?)),
            OrderedReadKind::Cursor => {
                self.check_ordered_scan_eligibility(column)?;
                (None, None)
            }
        };
        let prefix_budget = if let Some(fetch) = prefix_fetch
            && self.ordered_index == OrderedIndexMode::Auto
        {
            Some((
                fetch as u64,
                self.auto_prefix_budget(orderings, filter_plan, fetch)?,
            ))
        } else {
            None
        };
        let is_cursor = matches!(kind, OrderedReadKind::Cursor);
        let expr_filter = &filter_plan.expr_filter_plan;
        if stable_row_ids
            && (is_cursor || expr_filter.full_expr.is_some() || expr_filter.index_query.is_some())
        {
            return Err(OrderedIndexDecline::UnsupportedScan {
                column: column.clone(),
                reason: "the scan uses stable row ids with a predicate or a cursor".into(),
            });
        }
        if fetch.is_some()
            && self.ordered_index == OrderedIndexMode::Auto
            && let Some(limit) = self.limit.and_then(|l| usize::try_from(l).ok())
            && limit > MAX_NON_COVERING_ORDERED_SCAN_LIMIT
            && self
                .projection_plan
                .physical_projection
                .field_ids
                .iter()
                .any(|&id| id != field.id)
        {
            return Err(OrderedIndexDecline::UnsupportedScan {
                column: column.clone(),
                reason: format!(
                    "limit {limit} exceeds non-covering ordered scan threshold \
                     {MAX_NON_COVERING_ORDERED_SCAN_LIMIT}"
                )
                .into(),
            });
        }
        let residual_filter = |filter: String| OrderedIndexDecline::ResidualFilter {
            column: column.clone(),
            filter: filter.into(),
        };
        if let Some(expr) = filter_plan.post_materialization_expr() {
            return Err(residual_filter(format!("filter `{expr}`")));
        }
        let fragments = self.dataset.fragments();
        // Cursor pagination retains a single same-column search and complete index coverage.
        // An unindexed input would also need to honor the cursor's resume bound.
        let exact_index_query = match (&expr_filter.index_query, &expr_filter.full_expr) {
            (None, None) => None,
            (Some(index_query), _)
                if !is_cursor && !expr_filter.has_refine() && !index_query.needs_recheck() =>
            {
                Some(index_query)
            }
            (Some(index_query @ ScalarIndexExpr::Query(_)), _)
                if is_cursor && expr_filter.is_exact_index_search() =>
            {
                Some(index_query)
            }
            (_, Some(expr)) => return Err(residual_filter(format!("filter `{expr}`"))),
            (Some(index_query), None) => {
                return Err(residual_filter(format!("index query `{index_query}`")));
            }
        };
        let filter_covered = if let Some(index_query) = exact_index_query
            && !is_cursor
        {
            let (relevant_frags, _, stale_rows) = self
                .partition_frags_by_coverage(index_query, fragments.clone())
                .await
                .map_err(|source| OrderedIndexDecline::unreadable(column, None, source))?;
            if !stale_rows.is_empty() {
                return Err(residual_filter(format!(
                    "data overlay on filter `{}`",
                    expr_filter
                        .full_expr
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| index_query.to_string())
                )));
            }
            Some(
                relevant_frags
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect::<RoaringBitmap>(),
            )
        } else {
            None
        };
        let indices = self
            .dataset
            .load_indices()
            .await
            .map_err(|source| OrderedIndexDecline::unreadable(column, None, source))?;
        let pinned_same_col_index = match exact_index_query {
            Some(ScalarIndexExpr::Query(search))
                if indices.iter().any(|index| {
                    index.name == search.index_name && index.keyed_field() == Some(field.id)
                }) =>
            {
                Some(search.index_name.as_str())
            }
            _ => None,
        };
        if is_cursor
            && let Some(ScalarIndexExpr::Query(search)) = exact_index_query
            && pinned_same_col_index.is_none()
        {
            return Err(residual_filter(format!(
                "the filter's search of index '{}'",
                search.index_name
            )));
        }
        let options = SortOptions {
            descending: !ordering.ascending,
            nulls_first: ordering.nulls_first,
        };
        let dataset_frag_bitmap: RoaringBitmap = fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        let mut decline = OrderedIndexDecline::NoIndex {
            column: column.clone(),
        };
        let mut checked = HashSet::new();
        let mut ignored = Vec::new();
        struct CandidatePlan {
            usable_fragments: usize,
            has_pruning_query: bool,
            usable_bitmap: RoaringBitmap,
            exec: OrderedIndexScanExec,
        }
        let mut best_candidate: Option<CandidatePlan> = None;

        let mut coverage_verifier = None;
        for index in indices.iter() {
            if index.keyed_field() != Some(field.id)
                || pinned_same_col_index.is_some_and(|name| name != index.name)
                || !checked.insert(index.name.as_str())
            {
                continue;
            }
            if self.ignored_scalar_index_names.contains(&index.name) {
                ignored.push(index);
                continue;
            }
            let unreadable =
                |source| OrderedIndexDecline::unreadable(column, Some(&index.name), source);
            if !self
                .is_ordered_index(column, index)
                .await
                .map_err(unreadable)?
            {
                continue;
            }
            let is_coverage_unknown = indices
                .iter()
                .any(|segment| segment.name == index.name && segment.fragment_bitmap.is_none());
            if !is_cursor && is_coverage_unknown {
                decline = OrderedIndexDecline::PartialCoverage {
                    column: column.clone(),
                    index: index.name.clone(),
                    indexed_fragments: None,
                    fragments: fragments.len(),
                };
                continue;
            }
            let segments = load_named_scalar_segments(&self.dataset, column, &index.name)
                .await
                .map_err(unreadable)?;
            let Some(btree_bitmap) = segments
                .iter()
                .try_fold(RoaringBitmap::new(), |indexed, segment| {
                    Some(indexed | segment.fragment_bitmap.as_ref()?)
                })
            else {
                decline = OrderedIndexDecline::PartialCoverage {
                    column: column.clone(),
                    index: index.name.clone(),
                    indexed_fragments: None,
                    fragments: fragments.len(),
                };
                continue;
            };
            let usable_bitmap = match &filter_covered {
                Some(fc) => &(&btree_bitmap & fc) & &dataset_frag_bitmap,
                None => &btree_bitmap & &dataset_frag_bitmap,
            };
            let usable_fragments = usable_bitmap.len() as usize;
            let active_segments: Vec<IndexMetadata> = segments
                .into_iter()
                .filter(|segment| {
                    segment
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(|bm| !(bm & &usable_bitmap).is_empty())
                })
                .collect();
            if active_segments.is_empty()
                || usable_fragments == 0
                || ((fetch.is_none() || stable_row_ids) && usable_fragments < fragments.len())
            {
                decline = OrderedIndexDecline::PartialCoverage {
                    column: column.clone(),
                    index: index.name.clone(),
                    indexed_fragments: (!is_coverage_unknown)
                        .then(|| btree_bitmap.intersection_len(&dataset_frag_bitmap) as usize),
                    fragments: fragments.len(),
                };
                continue;
            }

            if stable_row_ids {
                if active_segments
                    .iter()
                    .any(|segment| !segment.results_are_row_addrs())
                {
                    decline = OrderedIndexDecline::UnsupportedScan {
                        column: column.clone(),
                        reason: format!("index '{}' stores stable row ids", index.name).into(),
                    };
                    continue;
                }
                if !coverage_verifier
                    .get_or_insert_with(|| OrderedCoverageVerifier::new(&self.dataset))
                    .matches_builds(&active_segments, &usable_bitmap)
                    .await
                    .map_err(unreadable)?
                {
                    decline = OrderedIndexDecline::UnsupportedScan {
                        column: column.clone(),
                        reason: format!(
                            "the build inputs for index '{}' cannot be verified on this \
                             stable-row-id snapshot",
                            index.name
                        )
                        .into(),
                    };
                    continue;
                }
            }

            let (pruning_query, rem_filter_expr) = match exact_index_query {
                Some(expr) => split_ordered_index_expr(expr, &index.name),
                None => (None, None),
            };
            let has_pruning_query = pruning_query.is_some();
            let scope_filter = (usable_fragments < fragments.len()).then_some(&usable_bitmap);
            let mut exec = match OrderedIndexScanExec::try_new_with_segments_from(
                self.dataset.clone(),
                active_segments,
                pruning_query,
                options,
                scope_filter,
                resume_after.clone(),
            )
            .await
            {
                Ok(exec) => exec,
                Err(source) if is_cursor => return Err(unreadable(source)),
                Err(source) => {
                    decline = unreadable(source);
                    continue;
                }
            };
            if let Some(rem_filter) = rem_filter_expr {
                exec =
                    exec.with_filter_expr(rem_filter, self.ordered_index == OrderedIndexMode::Auto);
            }

            if prefix_fetch.is_some() {
                let Some(equal_key_rows) = exec.max_equal_key_rows().map_err(unreadable)? else {
                    decline = OrderedIndexDecline::UnsupportedScan {
                        column: column.clone(),
                        reason:
                            "the index does not provide a verified page size for prefix sorting"
                                .into(),
                    };
                    continue;
                };
                if let Some((fetch, budget)) = prefix_budget
                    && fetch.saturating_add(equal_key_rows) > budget
                {
                    decline = OrderedIndexDecline::UnsupportedScan {
                        column: column.clone(),
                        reason: "the B-tree cannot bound tied rows within the prefix sort budget"
                            .into(),
                    };
                    continue;
                }
            }

            let is_better = best_candidate.as_ref().is_none_or(|prev| {
                (usable_fragments, has_pruning_query)
                    > (prev.usable_fragments, prev.has_pruning_query)
            });
            if is_better {
                let is_perfect = usable_fragments == fragments.len()
                    && (exact_index_query.is_none() || has_pruning_query);
                best_candidate = Some(CandidatePlan {
                    usable_fragments,
                    has_pruning_query,
                    usable_bitmap,
                    exec,
                });
                if is_perfect {
                    break;
                }
            }
        }

        if let Some(mut chosen) = best_candidate {
            let unreadable = |source| OrderedIndexDecline::unreadable(column, None, source);
            // A fast search reads only the fragments that the filter's index covers.
            let in_scope = |fragment: &Fragment| {
                !self.fast_search
                    || filter_covered
                        .as_ref()
                        .is_none_or(|covered| covered.contains(fragment.id as u32))
            };
            let unindexed_frags: Vec<Fragment> = fragments
                .iter()
                .filter(|fragment| {
                    !chosen.usable_bitmap.contains(fragment.id as u32) && in_scope(fragment)
                })
                .cloned()
                .collect();
            if let Some(fetch) = fetch
                && !unindexed_frags.is_empty()
            {
                let unindexed_filter = expr_filter
                    .full_expr
                    .as_ref()
                    .cloned()
                    .map(ExprFilterPlan::new_refine_only)
                    .unwrap_or_default();
                let mut unindexed_projection = self
                    .dataset
                    .empty_projection()
                    .union_column(column, OnMissing::Error)
                    .map_err(unreadable)?;
                if let Some(expr) = unindexed_filter.refine_expr.as_ref() {
                    let filter_cols = Planner::column_names_in_expr(expr);
                    unindexed_projection = unindexed_projection
                        .union_columns(filter_cols, OnMissing::Ignore)
                        .map_err(unreadable)?;
                }
                unindexed_projection.with_row_addr = true;
                let planned_unindexed = self
                    .filtered_read(
                        &unindexed_filter,
                        unindexed_projection,
                        false,
                        Some(Arc::new(unindexed_frags)),
                        None,
                        false,
                        session,
                    )
                    .await
                    .map_err(unreadable)?;
                let mut unindexed_plan = planned_unindexed.plan;
                if !planned_unindexed.filter_pushed_down
                    && let Some(expr) = unindexed_filter.refine_expr.as_ref()
                {
                    let planner = Planner::new(unindexed_plan.schema());
                    let optimized = planner.optimize_expr(expr.clone()).map_err(unreadable)?;
                    unindexed_plan = Arc::new(match session {
                        Some(session) => LanceFilterExec::try_new_with_session(
                            optimized,
                            unindexed_plan,
                            session,
                        )
                        .map_err(unreadable)?,
                        None => LanceFilterExec::try_new(optimized, unindexed_plan)
                            .map_err(unreadable)?,
                    });
                }
                let unindexed_projected: Arc<dyn ExecutionPlan> = Arc::new(
                    project(unindexed_plan, chosen.exec.schema().as_ref())
                        .map_err(|err| unreadable(Error::from(err)))?,
                );
                let merge_order = LexOrdering::from([
                    PhysicalSortExpr::new(Arc::new(Column::new(column, 0)), options),
                    PhysicalSortExpr::new(
                        Arc::new(Column::new(ROW_ADDR, 1)),
                        SortOptions::default(),
                    ),
                ]);
                let sorted_unindexed: Arc<dyn ExecutionPlan> = Arc::new(
                    SortExec::new(merge_order, unindexed_projected)
                        .with_preserve_partitioning(true)
                        .with_fetch(Some(fetch)),
                );
                chosen.exec = chosen
                    .exec
                    .with_extra_sorted_inputs(vec![sorted_unindexed])
                    .map_err(unreadable)?;
            }
            let plan = if let Some(fetch) = fetch {
                chosen.exec.with_fetch(Some(fetch)).ok_or_else(|| {
                    unreadable(Error::internal(
                        "OrderedIndexScanExec does not accept a fetch",
                    ))
                })?
            } else {
                Arc::new(chosen.exec)
            };
            filter_plan.disable_refine();
            return Ok(OrderedRead { plan, prefix_fetch });
        }

        if matches!(decline, OrderedIndexDecline::NoIndex { .. }) {
            let mut ignored_indices = Vec::new();
            for index in ignored {
                // The scan never reads an ignored index, so an error loading one
                // only leaves it out of the reason.
                if self.is_ordered_index(column, index).await.unwrap_or(false) {
                    ignored_indices.push(index.name.clone());
                }
            }
            if !ignored_indices.is_empty() {
                return Err(OrderedIndexDecline::IgnoredIndices {
                    column: column.clone(),
                    indices: ignored_indices,
                });
            }
        }
        Err(decline)
    }

    /// Skip metadata and index reads when the suffix take is unlikely to beat
    /// a sequential Top-K scan. For eligible scans, return the combined budget
    /// for the number of fetched rows and rows tied at the final key.
    fn auto_prefix_budget(
        &self,
        orderings: &[ColumnOrdering],
        filter_plan: &FilterPlan,
        fetch: usize,
    ) -> Result<u64, OrderedIndexDecline> {
        // On small tables sequential scans can be cheaper than opening the
        // index even for a very small page.
        const MIN_DATASET_ROWS: usize = 100_001;
        // Leave room for additional random I/O and decoding during the suffix
        // take. A filtered plan needs its own estimate of qualifying rows.
        const ROWS_PER_CANDIDATE: usize = 16;
        const MAX_CANDIDATES: usize = 1_000_000;
        let column = &orderings[0].column_name;
        let decline = |reason: &'static str| OrderedIndexDecline::UnsupportedScan {
            column: column.clone(),
            reason: reason.into(),
        };
        let expr = &filter_plan.expr_filter_plan;
        if expr.full_expr.is_some()
            || expr.index_query.is_some()
            || filter_plan.query_filter.is_some()
            || filter_plan.post_materialization_expr().is_some()
        {
            return Err(decline(
                "automatic prefix sorting requires an unfiltered scan",
            ));
        }
        let rows = self
            .dataset
            .fragments()
            .iter()
            .try_fold(0_usize, |rows, fragment| {
                rows.checked_add(fragment.num_rows()?)
            })
            .unwrap_or_default();
        let budget = (rows / ROWS_PER_CANDIDATE).min(MAX_CANDIDATES);
        if rows < MIN_DATASET_ROWS || fetch > budget {
            return Err(decline(
                "the dataset is too small for the requested prefix sort fetch",
            ));
        }
        let schema = self.dataset.schema();
        if !orderings.iter().all(|ordering| {
            schema.fields.iter().any(|field| {
                field.name == ordering.column_name && field.data_type().primitive_width().is_some()
            })
        }) {
            return Err(decline(
                "automatic prefix sorting requires fixed-width sort columns",
            ));
        }
        Ok(budget as u64)
    }

    async fn is_ordered_index(&self, column: &str, index: &IndexMetadata) -> crate::Result<bool> {
        let details = IndexDetails(fetch_index_details(&self.dataset, column, index).await?);
        Ok(!details.is_vector()
            && details.get_plugin()?.ordering_capability(&details.0)
                == IndexOrderingCapability::Bidirectional)
    }

    /// Returns `offset + limit` when the dataset and the scan's options let an
    /// ordered read stop there, or the reason they do not.
    fn ordered_fetch(&self, column: &str) -> Result<usize, OrderedIndexDecline> {
        let offset = self.offset.unwrap_or(0);
        let Some(limit) = self.limit else {
            return Err(OrderedIndexDecline::NoLimit {
                column: column.to_owned(),
            });
        };
        let Some(fetch) = offset
            .checked_add(limit)
            .and_then(|fetch| usize::try_from(fetch).ok())
        else {
            return Err(OrderedIndexDecline::UnsupportedScan {
                column: column.to_owned(),
                reason: format!(
                    "offset {offset} plus limit {limit} overflows the number of rows the read \
                     can fetch"
                )
                .into(),
            });
        };
        self.check_ordered_scan_eligibility(column)?;
        Ok(fetch)
    }

    fn check_ordered_scan_eligibility(&self, column: &str) -> Result<(), OrderedIndexDecline> {
        let dataset_fragments = self.dataset.fragments();
        let unsupported: Option<Cow<'static, str>> = if self
            .dataset
            .manifest()
            .data_storage_format
            .lance_file_format()
            == ConcreteFileVersion::V1
        {
            Some("the dataset stores its rows in the legacy file format".into())
        } else if let Some(fragments) = self
            .fragments
            .as_ref()
            .filter(|fragments| *fragments != dataset_fragments.as_ref())
        {
            // The node applies the dataset's deletion files, not the list's, and has to
            // skip the index rows of every other fragment, which can be most of the index.
            Some(
                format!(
                    "the scan reads a list of {} fragments that differs from the dataset's {} \
                     fragments",
                    fragments.len(),
                    dataset_fragments.len()
                )
                .into(),
            )
        } else if self.include_deleted_rows {
            Some("the scan includes deleted rows".into())
        } else {
            None
        };
        if let Some(reason) = unsupported {
            return Err(OrderedIndexDecline::UnsupportedScan {
                column: column.to_owned(),
                reason,
            });
        }
        let filter = if self.external_row_mask.is_some() {
            Some("the row id prefilter")
        } else if self.physical_row_addr_prefilter.is_some() {
            Some("the physical row address prefilter")
        } else {
            None
        };
        if let Some(filter) = filter {
            return Err(OrderedIndexDecline::ResidualFilter {
                column: column.to_owned(),
                filter: filter.into(),
            });
        }
        Ok(())
    }
}

/// Extract at most one conjunctive leaf query targeting `index_name` for B-tree
/// page pruning while preserving all remaining predicates as an exact row-address
/// filter expression.
fn split_ordered_index_expr(
    expr: &ScalarIndexExpr,
    index_name: &str,
) -> (Option<Arc<dyn AnyQuery>>, Option<ScalarIndexExpr>) {
    fn extract_once(
        expr: &ScalarIndexExpr,
        index_name: &str,
        extracted: &mut Option<Arc<dyn AnyQuery>>,
    ) -> Option<ScalarIndexExpr> {
        match expr {
            ScalarIndexExpr::Query(search)
                if extracted.is_none() && search.index_name == index_name =>
            {
                *extracted = Some(search.query.clone());
                None
            }
            ScalarIndexExpr::And(lhs, rhs) => {
                let left = extract_once(lhs, index_name, extracted);
                let right = extract_once(rhs, index_name, extracted);
                match (left, right) {
                    (None, None) => None,
                    (Some(only), None) | (None, Some(only)) => Some(only),
                    (Some(l), Some(r)) => Some(ScalarIndexExpr::And(Box::new(l), Box::new(r))),
                }
            }
            _ => Some(expr.clone()),
        }
    }

    let mut pruning = None;
    let remaining = extract_once(expr, index_name, &mut pruning);
    (pruning, remaining)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, Int64Array, RecordBatch,
        RecordBatchIterator, StringArray, StructArray, UInt64Array,
        cast::AsArray,
        types::{Int32Type, Int64Type, UInt64Type},
    };
    use arrow_schema::{DataType, Field, Schema, SortOptions};
    use arrow_select::concat::concat_batches;
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{ROW_ADDR, ROW_ADDR_FIELD, utils::address::RowAddress};
    use lance_datafusion::exec::{
        ExecutionMetricValue, ExecutionOutcome, LanceExecutionOptions, analyze_plan_report,
    };
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::btree::BTreeParameters;
    use lance_index::scalar::minhash_lsh::MinHashQuery;
    use lance_index::scalar::{
        BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
    };
    use lance_io::utils::testing::TestBackendWrapper;
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};
    use lance_table::format::IndexMetadata;
    use rstest::rstest;

    use super::super::{ColumnOrdering, RowAddrMask, RowAddrTreeMap, Scanner};
    use super::{OrderedIndexDecline, OrderedIndexMode};
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::dataset::{UpdateBuilder, WriteDestination, WriteParams, builder::DatasetBuilder};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::covering::declare_covering;
    use crate::{Dataset, Error};

    const ROWS: i32 = 300;
    const FRAGMENT_ROWS: usize = 100;
    const INDEX: &str = "ts_idx";

    fn rows(ids: Range<i32>) -> RecordBatch {
        let keys = Int32Array::from_iter(
            ids.clone()
                .map(|id| (id % 40 != 3).then_some(id * 37 % ROWS)),
        );
        let values =
            Int64Array::from_iter(keys.iter().map(|key| key.map(|key| i64::from(key) * 10)));
        let nested = StructArray::from(vec![(
            Arc::new(Field::new("k", DataType::Int32, true)),
            Arc::new(keys.clone()) as ArrayRef,
        )]);
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(Float32Array::from_iter_values(
                ids.clone().flat_map(|id| [id as f32; 2]),
            )),
            None,
        )
        .unwrap();
        let text = StringArray::from_iter_values(
            ids.clone()
                .map(|id| if id % 2 == 0 { "even" } else { "odd" }),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("ts", DataType::Int32, true)
                .with_metadata(HashMap::from([("unit".into(), "s".into())])),
            Field::new("v", DataType::Int64, true),
            Field::new("s", nested.data_type().clone(), false),
            Field::new("vec", vectors.data_type().clone(), false),
            Field::new("text", DataType::Utf8, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(keys),
                Arc::new(values),
                Arc::new(nested),
                Arc::new(vectors),
                Arc::new(text),
            ],
        )
        .unwrap()
    }

    async fn write(uri: &str, params: WriteParams) -> Dataset {
        let batch = rows(0..ROWS);
        let params = WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            ..params
        };
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(params),
        )
        .await
        .unwrap()
    }

    fn btree() -> ScalarIndexParams {
        ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)
    }

    async fn delete(dataset: &mut Dataset) {
        dataset
            .delete("ts < 3 OR ts > 296 OR ts % 11 = 5 OR id = 43")
            .await
            .unwrap();
    }

    async fn dataset(params: WriteParams) -> Dataset {
        let mut dataset = write("memory://", params).await;
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        delete(&mut dataset).await;
        dataset
    }

    /// Declares `v` as a covering column of every segment of `ts_idx`.
    async fn cover_v(dataset: &mut Dataset) {
        let segments = dataset.load_indices_by_name(INDEX).await.unwrap().len();
        for _ in 0..segments {
            declare_covering(dataset, "ts", "v").await;
        }
    }

    async fn scan(
        dataset: &Dataset,
        configure: &impl Fn(&mut Scanner),
        mode: OrderedIndexMode,
    ) -> (String, RecordBatch) {
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        scanner.ordered_index(mode);
        let plan = scanner.explain_plan(false).await.unwrap();
        (plan, scanner.try_into_batch().await.unwrap())
    }

    enum Expect<'a> {
        OrderedScan(&'a str),
        Sort { reason_prefix: &'a str },
    }

    async fn assert_ordered_read(
        dataset: &Dataset,
        configure: impl Fn(&mut Scanner),
        expect: Expect<'_>,
    ) -> RecordBatch {
        let (plan, rows) = scan(dataset, &configure, OrderedIndexMode::Auto).await;
        let (sorted_plan, sorted_rows) = scan(dataset, &configure, OrderedIndexMode::Off).await;
        assert!(!sorted_plan.contains("OrderedIndexScan"), "{sorted_plan}");
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        let verbose_plan = scanner.explain_plan(true).await.unwrap();
        let required_plan = scanner
            .ordered_index(OrderedIndexMode::Required)
            .explain_plan(true)
            .await;
        match expect {
            Expect::OrderedScan(node) => {
                assert!(plan.contains(node) && !plan.contains("SortExec"), "{plan}");
                assert!(!verbose_plan.contains("declined"), "{verbose_plan}");
                assert_eq!(required_plan.unwrap(), verbose_plan);
            }
            Expect::Sort { reason_prefix } => {
                assert_eq!(plan, sorted_plan);
                let declined = format!("OrderedIndexScan declined: {reason_prefix}");
                let last_line = verbose_plan.lines().last().unwrap();
                assert!(
                    last_line.starts_with(&declined)
                        && verbose_plan.matches("declined").count() == 1
                        && !plan.contains("declined"),
                    "{verbose_plan}"
                );
                let error = required_plan.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                assert!(error.to_string().contains(&declined), "{error}");
                let planning_error = scanner.create_plan().await.unwrap_err();
                assert_eq!(error.to_string(), planning_error.to_string());
            }
        }
        assert_eq!(rows, sorted_rows);
        rows
    }

    #[rstest]
    #[case::off("off", OrderedIndexMode::Off)]
    #[case::auto("auto", OrderedIndexMode::Auto)]
    #[case::upper_case("AUTO", OrderedIndexMode::Auto)]
    #[case::mixed_case("Off", OrderedIndexMode::Off)]
    #[case::required("required", OrderedIndexMode::Required)]
    #[case::upper_case_required("REQUIRED", OrderedIndexMode::Required)]
    fn test_ordered_index_mode_parses_names(#[case] name: &str, #[case] mode: OrderedIndexMode) {
        assert_eq!(name.parse::<OrderedIndexMode>().unwrap(), mode);
        assert_eq!(mode.to_string().parse::<OrderedIndexMode>().unwrap(), mode);
    }

    #[rstest]
    #[case::unknown("sorted")]
    #[case::empty("")]
    #[case::padded(" auto")]
    fn test_ordered_index_mode_rejects_unknown_names(#[case] name: &str) {
        let error = name.parse::<OrderedIndexMode>().unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let expected =
            format!("unknown ordered_index mode '{name}', expected one of: off, auto, required");
        assert!(error.to_string().contains(&expected), "{error}");
    }

    fn order_by_ts(scanner: &mut Scanner) -> &mut Scanner {
        scanner
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap()
    }

    #[rstest]
    #[tokio::test]
    async fn test_ordered_read_replaces_the_sort(
        #[values(true, false)] ascending: bool,
        #[values(true, false)] nulls_first: bool,
        #[values(
            None,
            Some("ts BETWEEN 20 AND 80"),
            Some("ts = 42"),
            Some("ts IN (3, 50, 77, 200)"),
            Some("ts IS NULL")
        )]
        filter: Option<&str>,
        #[values(false, true)] covered: bool,
    ) {
        let mut dataset = dataset(WriteParams::default()).await;
        if covered {
            cover_v(&mut dataset).await;
        }
        let ordering = ColumnOrdering {
            ascending,
            nulls_first,
            column_name: "ts".into(),
        };
        let order = SortOptions {
            descending: !ascending,
            nulls_first,
        };
        for (columns, limit, offset) in [(&["v"][..], 7, 0), (&["ts", "v"][..], 5, 4)] {
            let configure = |scanner: &mut Scanner| {
                scanner
                    .project(columns)
                    .unwrap()
                    .order_by(Some(vec![ordering.clone()]))
                    .unwrap()
                    .limit(Some(limit), Some(offset))
                    .unwrap();
                if let Some(filter) = filter {
                    scanner.filter(filter).unwrap();
                }
            };
            let node = format!(
                "OrderedIndexScan: index={INDEX}, order=[ts {order}], fetch={}",
                offset + limit
            );
            let rows = assert_ordered_read(&dataset, configure, Expect::OrderedScan(&node)).await;
            assert_eq!(rows.schema().fields().len(), columns.len());
            if offset == 0 {
                assert!(rows.num_rows() > 0, "{filter:?} selects live rows");
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_ordered_read_takes_row_ids_with_every_fragment_listed(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let dataset = dataset(WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        })
        .await;
        let fragments = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.metadata().clone())
            .collect::<Vec<_>>();
        let configure = |scanner: &mut Scanner| {
            scanner
                .project(&["id", "ts"])
                .unwrap()
                .with_row_id()
                .with_fragments(fragments.clone())
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                .unwrap()
                .limit(Some(20), Some(3))
                .unwrap();
        };
        let node = format!("OrderedIndexScan: index={INDEX}, order=[ts DESC NULLS LAST], fetch=23");
        let rows = assert_ordered_read(&dataset, configure, Expect::OrderedScan(&node)).await;
        assert_eq!(rows.num_rows(), 20);
    }

    #[rstest]
    #[case::key_only(&["ts"], None, 16, 2, None, ONE_SEGMENT)]
    #[case::taken_column(&["ts", "v"], None, 16, 2, None, ONE_SEGMENT)]
    #[case::limit_not_a_multiple(&["ts"], None, 15, 2, None, ONE_SEGMENT)]
    #[case::index_filter(&["ts"], Some("ts >= 5"), 16, 2, None, ONE_SEGMENT)]
    #[case::larger_than_a_page(&["ts", "v"], None, 16, 8, Some(4), ONE_SEGMENT)]
    #[case::key_only_in_segments(&["ts"], None, 16, 2, None, SEGMENT_PER_FRAGMENT)]
    #[case::taken_column_in_segments(&["ts", "v"], None, 16, 2, None, SEGMENT_PER_FRAGMENT)]
    #[tokio::test]
    async fn test_ordered_read_honors_batch_size(
        #[case] columns: &[&str],
        #[case] filter: Option<&str>,
        #[case] limit: i32,
        #[case] batch_size: usize,
        #[case] page_rows: Option<u64>,
        #[case] segment_fragments: &[&[u32]],
    ) {
        let keys = Int32Array::from_iter_values((0..48).map(|row| row * 7 % 48));
        let values =
            Int64Array::from_iter_values(keys.values().iter().map(|&key| i64::from(key) * 10));
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int32, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(keys), Arc::new(values)]).unwrap();
        let params = WriteParams {
            max_rows_per_file: 16,
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);
        let page = BTreeParameters {
            zone_size: page_rows,
            ..Default::default()
        };
        let index_params = btree().with_params(&page);
        index_segments(&mut dataset, &index_params, segment_fragments).await;

        let mut scanner = dataset.scan();
        scanner
            .project(columns)
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(limit.into()), None)
            .unwrap()
            .batch_size(batch_size);
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        let plan = scanner.explain_plan(false).await.unwrap();
        let shown_segments = match segment_fragments.len() {
            1 => String::new(),
            count => format!(", segments={count}"),
        };
        assert!(
            plan.contains(&format!(
                "OrderedIndexScan: index={INDEX}{shown_segments}, order="
            )) && !plan.contains("SortExec"),
            "{plan}"
        );
        let batches = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let sizes = batches
            .iter()
            .map(RecordBatch::num_rows)
            .collect::<Vec<_>>();
        assert!(
            sizes.iter().all(|&rows| rows <= batch_size),
            "batch sizes {sizes:?} exceed batch_size {batch_size}"
        );

        let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
        let first = if filter.is_some() { 5 } else { 0 };
        let expected_keys = (first..first + limit).collect::<Vec<_>>();
        let keys = rows["ts"].as_primitive::<Int32Type>().values();
        assert_eq!(keys.to_vec(), expected_keys);
        if columns.contains(&"v") {
            let expected_values = expected_keys.iter().map(|&key| i64::from(key) * 10);
            let values = rows["v"].as_primitive::<Int64Type>().values();
            assert_eq!(values.to_vec(), expected_values.collect::<Vec<_>>());
        }
    }

    #[rstest]
    #[case::scalar_index_disabled(|scanner: &mut Scanner| {
        scanner.use_scalar_index(false);
    }, "use_scalar_index=false turns off ordered index reads for column 'ts'")]
    #[case::no_limit(|scanner: &mut Scanner| {
        scanner.limit(None, Some(3)).unwrap();
    }, "the scan has no limit, so an ordered index read of column 'ts' could not stop early")]
    #[case::offset_plus_limit_overflows(|scanner: &mut Scanner| {
        scanner.limit(Some(i64::MAX), Some(i64::MAX)).unwrap();
    }, "column 'ts' cannot be read in key order from an index because offset 9223372036854775807 plus limit 9223372036854775807 overflows the number of rows the read can fetch")]
    #[case::unindexed_order_column(|scanner: &mut Scanner| {
        scanner
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("v".into())]))
            .unwrap();
    }, "column 'v' has no ordered index that this scan can read")]
    #[case::filter_on_another_column(|scanner: &mut Scanner| {
        scanner.filter("v > 100").unwrap();
    }, "filter `v > Int64(100)` is not one exact search of an index on column 'ts', so an ordered read cannot apply it before the limit")]
    #[case::filter_with_a_residual(|scanner: &mut Scanner| {
        scanner.filter("ts > 5 AND v < 2000").unwrap();
    }, "filter `ts > Int32(5) AND v < Int64(2000)` is not one exact search of an index on column 'ts', so an ordered read cannot apply it before the limit")]
    #[case::row_id_prefilter(|scanner: &mut Scanner| {
        scanner.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0..50)));
    }, "the row id prefilter is not one exact search of an index on column 'ts', so an ordered read cannot apply it before the limit")]
    #[case::physical_row_prefilter(|scanner: &mut Scanner| {
        scanner.with_physical_row_addr_prefilter(RowAddrTreeMap::from_iter(0..50));
    }, "the physical row address prefilter is not one exact search of an index on column 'ts', so an ordered read cannot apply it before the limit")]
    #[case::deleted_rows_included(|scanner: &mut Scanner| {
        scanner.with_row_id().include_deleted_rows();
    }, "column 'ts' cannot be read in key order from an index because the scan includes deleted rows")]
    #[case::fragment_subset(|scanner: &mut Scanner| {
        let fragments = scanner.dataset.fragments()[1..].to_vec();
        scanner.with_fragments(fragments);
    }, "column 'ts' cannot be read in key order from an index because the scan reads a list of 2 fragments that differs from the dataset's 3 fragments")]
    #[case::row_id_take(|scanner: &mut Scanner| {
        scanner.filter("_rowid IN (1, 2, 3)").unwrap();
    }, "filter `_rowid = UInt64(1) OR _rowid = UInt64(2) OR _rowid = UInt64(3)` is not one exact search of an index on column 'ts', so an ordered read cannot apply it before the limit")]
    #[case::vector_search(|scanner: &mut Scanner| {
        scanner.nearest("vec", &Float32Array::from(vec![10.0, 10.0]), 30).unwrap();
    }, "the scan runs a vector search, which an ordered index read of column 'ts' cannot serve")]
    #[case::vector_search_unordered_results(|scanner: &mut Scanner| {
        scanner
            .nearest("vec", &Float32Array::from(vec![10.0, 10.0]), 30)
            .unwrap()
            .ordered_results(false);
    }, "the scan runs a vector search, which an ordered index read of column 'ts' cannot serve")]
    #[tokio::test]
    async fn test_ordered_decline_scan_options(
        #[case] decline: fn(&mut Scanner),
        #[case] reason: &str,
        #[values(false, true)] covered: bool,
    ) {
        let mut dataset = dataset(WriteParams::default()).await;
        if covered {
            cover_v(&mut dataset).await;
        }
        let configure = |scanner: &mut Scanner| {
            decline(order_by_ts(scanner));
        };
        let expect = Expect::Sort {
            reason_prefix: reason,
        };
        assert_ordered_read(&dataset, configure, expect).await;
    }

    #[rstest]
    #[case::descending(None, false)]
    #[case::nulls_first_with_mask(Some("cat = 1"), true)]
    #[tokio::test]
    async fn test_required_ordered_read_sorts_equal_prefixes(
        #[case] filter: Option<&str>,
        #[case] nulls_first: bool,
    ) {
        let tied_rows = |ids: Range<i32>| {
            let ids = ids.rev().collect::<Vec<_>>();
            arrow_array::record_batch!(
                (
                    "ts",
                    Int32,
                    ids.iter()
                        .map(|i| (i % 3 != 0).then_some(i % 3))
                        .collect::<Vec<_>>()
                ),
                ("cat", Int32, ids.iter().map(|i| i % 2).collect::<Vec<_>>()),
                ("id", Int32, ids.clone()),
                (
                    "payload",
                    Utf8,
                    ids.iter().map(|i| format!("row_{i}")).collect::<Vec<_>>()
                )
            )
            .unwrap()
        };
        let first = tied_rows(0..48);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(first.clone())], first.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(4),
            ..Default::default()
        });
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &params,
                false,
            )
            .await
            .unwrap();
        if filter.is_some() {
            dataset
                .create_index(
                    &["cat"],
                    IndexType::Bitmap,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }
        let second = tied_rows(48..96);
        dataset
            .append(
                RecordBatchIterator::new([Ok(second.clone())], second.schema()),
                None,
            )
            .await
            .unwrap();

        let configure = |scan: &mut Scanner| {
            scan.project(&["payload"]).unwrap();
            scan.order_by(Some(vec![
                ColumnOrdering {
                    ascending: false,
                    nulls_first,
                    column_name: "ts".into(),
                },
                ColumnOrdering::asc_nulls_last("id".into()),
            ]))
            .unwrap()
            .limit(Some(7), Some(3))
            .unwrap();
            scan.batch_size(4);
            if let Some(filter) = filter {
                scan.filter(filter).unwrap();
            }
        };

        let mut scanner = dataset.scan();
        configure(&mut scanner);
        let error = scanner
            .ordered_index(OrderedIndexMode::Required)
            .explain_plan(true)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("covers 1 of the dataset's 2 fragments"),
            "{error}"
        );

        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let (plan, actual) = scan(&dataset, &configure, OrderedIndexMode::Required).await;
        assert!(plan.contains("SortExec: TopK(fetch=10)"), "{plan}");
        assert!(plan.contains("sort_prefix=[ts@0 DESC"), "{plan}");
        let scan_line = plan
            .lines()
            .find(|line| line.contains("OrderedIndexScan:"))
            .unwrap();
        assert!(!scan_line.contains("fetch="), "{plan}");
        assert!(scan_line.contains("segments=2"), "{plan}");
        let (baseline, expected) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
        assert!(!baseline.contains("sort_prefix="), "{baseline}");
        assert_eq!(actual.num_rows(), 7);
        assert_eq!(actual, expected);
        let (auto, rows) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
        assert_eq!(auto, baseline);
        assert_eq!(rows, expected);
    }

    #[rstest]
    #[case::coarse(false, true)]
    #[case::large_interior_group(true, false)]
    #[tokio::test]
    async fn test_auto_prefix_topk_respects_tie_budget(
        #[case] skewed: bool,
        #[case] uses_index: bool,
    ) {
        let ids = (0..102_400_i32).rev().collect::<Vec<_>>();
        let timestamps = ids
            .iter()
            .map(|&id| {
                if !skewed {
                    id / 63
                } else if id < 1024 {
                    0
                } else if id < 101_376 {
                    1
                } else {
                    2
                }
            })
            .collect::<Vec<_>>();
        let batch =
            arrow_array::record_batch!(("ts", Int32, timestamps), ("id", Int32, ids)).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 32_768,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(512),
            ..Default::default()
        });
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &params,
                false,
            )
            .await
            .unwrap();

        let configure = |scan: &mut Scanner| {
            scan.order_by(Some(vec![
                ColumnOrdering::desc_nulls_last("ts".into()),
                ColumnOrdering::asc_nulls_last("id".into()),
            ]))
            .unwrap()
            .limit(Some(10), Some(1_100))
            .unwrap();
        };
        let (auto, actual) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
        let (off, expected) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
        assert_eq!(actual, expected);
        assert_eq!(auto.contains("OrderedIndexScan:"), uses_index, "{auto}");
        assert_eq!(
            auto.contains("sort_prefix=[ts@0 DESC"),
            uses_index,
            "{auto}"
        );
        if !uses_index {
            assert_eq!(auto, off);
        }
    }

    #[tokio::test]
    async fn test_ordered_decline_with_ordered_index_off() {
        let dataset = dataset(WriteParams::default()).await;
        let mut scanner = dataset.scan();
        order_by_ts(&mut scanner).ordered_index(OrderedIndexMode::Off);
        let plan = scanner.explain_plan(true).await.unwrap();
        assert!(
            plan.ends_with(
                "OrderedIndexScan declined: ordered_index=off turns off ordered index reads \
                 for column 'ts'\n"
            ),
            "{plan}"
        );
    }

    #[tokio::test]
    async fn test_ordered_decline_precedes_a_failing_source() {
        let dataset = dataset(WriteParams::default()).await;
        let mut scanner = dataset.scan();
        order_by_ts(&mut scanner)
            .minhash_search(MinHashQuery::new("even", "text"))
            .unwrap();
        let source_error = scanner.explain_plan(false).await.unwrap_err();
        assert!(
            source_error
                .to_string()
                .contains("No MinHash LSH index found for column text"),
            "{source_error}"
        );
        let error = scanner
            .ordered_index(OrderedIndexMode::Required)
            .explain_plan(false)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains(
                "OrderedIndexScan declined: the scan runs a MinHash search, which an ordered \
                 index read of column 'ts' cannot serve"
            ),
            "{error}"
        );
    }

    const ONE_SEGMENT: &[&[u32]] = &[&[0, 1, 2]];
    const SEGMENT_PER_FRAGMENT: &[&[u32]] = &[&[0], &[1], &[2]];
    const IGNORED_TS_INDEX: &str =
        "every ordered index on column 'ts' is ignored by the scan: 'ts_idx'";

    #[rstest]
    #[case::order_column_index(
        INDEX,
        ONE_SEGMENT,
        Expect::Sort { reason_prefix: IGNORED_TS_INDEX }
    )]
    #[case::order_column_index_in_three_segments(
        INDEX,
        SEGMENT_PER_FRAGMENT,
        Expect::Sort { reason_prefix: IGNORED_TS_INDEX }
    )]
    #[case::unrelated_index(
        "id_idx",
        ONE_SEGMENT,
        Expect::OrderedScan("OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10")
    )]
    #[tokio::test]
    async fn test_ordered_read_skips_ignored_indices(
        #[case] ignored: &str,
        #[case] segment_fragments: &[&[u32]],
        #[case] expect: Expect<'static>,
        #[values(false, true)] covered: bool,
    ) {
        let mut dataset = segmented_dataset("memory://", segment_fragments).await;
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        if covered {
            cover_v(&mut dataset).await;
        }
        let configure = |scanner: &mut Scanner| {
            order_by_ts(scanner).with_ignored_scalar_indices([ignored]);
        };
        assert_ordered_read(&dataset, configure, expect).await;
    }

    #[rstest]
    #[case::first_ignored(INDEX, "ts_idx_2")]
    #[case::second_ignored("ts_idx_2", INDEX)]
    #[tokio::test]
    async fn test_ordered_read_serves_a_kept_index_beside_an_ignored_one(
        #[case] ignored: &str,
        #[case] kept: &str,
    ) {
        let mut dataset = dataset(WriteParams::default()).await;
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some("ts_idx_2".into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        let configure = |scanner: &mut Scanner| {
            order_by_ts(scanner).with_ignored_scalar_indices([ignored]);
        };
        let node = format!("OrderedIndexScan: index={kept}, order=[ts ASC NULLS LAST], fetch=10");
        assert_ordered_read(&dataset, configure, Expect::OrderedScan(&node)).await;
    }

    /// Overwrites `column` with `value` in the row whose `ts` is `key`.
    async fn overlay(dataset: Dataset, column: &str, key: i32, value: i32) -> Dataset {
        let batch = dataset
            .scan()
            .project(&["ts"])
            .unwrap()
            .with_row_address()
            .filter(&format!("ts = {key}"))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch["ts"].as_primitive::<Int32Type>().value(0), key);
        let addr = batch[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
        let field_id = dataset.schema().field(column).unwrap().id;
        let mut overlay = dataset
            .get_fragment(RowAddress::from(addr).fragment_id() as usize)
            .unwrap()
            .write_overlay(&dataset.schema().project_by_ids(&[field_id], true))
            .await
            .unwrap();
        let values = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                ROW_ADDR_FIELD.clone(),
                Field::from(dataset.schema().field(column).unwrap()),
            ])),
            vec![
                Arc::new(UInt64Array::from(vec![addr])),
                Arc::new(Int32Array::from(vec![value])),
            ],
        )
        .unwrap();
        overlay.write_batch(&values).await.unwrap();
        let group = overlay.finish().await.unwrap().unwrap();
        let read_version = dataset.version().version;
        Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset)),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap()
    }

    #[rstest]
    #[case::one_segment(
        ONE_SEGMENT,
        1,
        "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10"
    )]
    #[case::every_segment_of_three(
        SEGMENT_PER_FRAGMENT,
        3,
        "OrderedIndexScan: index=ts_idx, segments=3, order=[ts ASC NULLS LAST], fetch=10"
    )]
    #[case::one_segment_of_three(
        SEGMENT_PER_FRAGMENT,
        1,
        "OrderedIndexScan: index=ts_idx, segments=3, order=[ts ASC NULLS LAST], fetch=10"
    )]
    #[tokio::test]
    async fn test_ordered_read_serves_a_covered_index_by_its_key(
        #[case] segment_fragments: &[&[u32]],
        #[case] covered_segments: usize,
        #[case] node: &str,
    ) {
        let mut dataset = segmented_dataset("memory://", segment_fragments).await;
        let (ts_id, id_id) = declare_covering(&mut dataset, "ts", "id").await;
        for _ in 1..covered_segments {
            declare_covering(&mut dataset, "ts", "id").await;
        }
        let segments = dataset.load_indices_by_name(INDEX).await.unwrap();
        let covered = segments
            .iter()
            .filter(|segment| segment.fields == [ts_id, id_id]);
        assert_eq!(covered.count(), covered_segments);
        let configure = |scanner: &mut Scanner| {
            order_by_ts(scanner.project(&["id", "ts"]).unwrap());
        };
        assert_ordered_read(&dataset, configure, Expect::OrderedScan(node)).await;

        let dataset = overlay(dataset, "id", 4, -4).await;
        let rows = assert_ordered_read(&dataset, configure, Expect::OrderedScan(node)).await;
        assert!(
            rows["id"]
                .as_primitive::<Int32Type>()
                .values()
                .contains(&-4)
        );

        let dataset = overlay(dataset, "ts", 6, 1000).await;
        let expect = Expect::Sort {
            reason_prefix: IndexShape::NewerKeyOverlay.reason(),
        };
        assert_ordered_read(&dataset, configure, expect).await;
    }

    async fn segmented_dataset(uri: &str, segment_fragments: &[&[u32]]) -> Dataset {
        let mut dataset = write(uri, WriteParams::default()).await;
        index_segments(&mut dataset, &btree(), segment_fragments).await;
        delete(&mut dataset).await;
        dataset
    }

    async fn index_segments(
        dataset: &mut Dataset,
        params: &ScalarIndexParams,
        segment_fragments: &[&[u32]],
    ) {
        let mut segments = Vec::new();
        for fragment_ids in segment_fragments {
            let segment = dataset
                .create_index_builder(&["ts"], IndexType::BTree, params)
                .name(INDEX.into())
                .fragments(fragment_ids.to_vec())
                .execute_uncommitted()
                .await
                .unwrap();
            segments.push(segment);
        }
        dataset
            .commit_existing_index_segments(INDEX, "ts", segments)
            .await
            .unwrap();
    }

    async fn write_stable_fragments(num_rows: i32, fragment_rows: usize) -> Dataset {
        let batch = rows(0..num_rows);
        let schema = batch.schema();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: fragment_rows,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn test_ordered_stable_rows_declines_multiple_sort_keys() {
        let dataset = dataset(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .await;
        assert_ordered_read(
            &dataset,
            |scanner| {
                scanner
                    .order_by(Some(vec![
                        ColumnOrdering::desc_nulls_last("ts".into()),
                        ColumnOrdering::asc_nulls_last("id".into()),
                    ]))
                    .unwrap()
                    .limit(Some(10), Some(3))
                    .unwrap();
            },
            Expect::Sort {
                reason_prefix: "the scan orders by 2 columns (ts, id), and an ordered index read serves one",
            },
        )
        .await;
    }

    #[tokio::test]
    async fn test_ordered_stable_rows_declines_excess_historical_deletion_reads() {
        // Changing 17 external deletion-vector pairs may need 34 reads.
        let mut dataset = write_stable_fragments(68, 4).await;
        dataset.delete("id % 4 = 0").await.unwrap();
        let built = dataset.clone();
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        dataset.delete("id % 4 = 1").await.unwrap();
        assert_eq!(dataset.fragments().len(), 17);
        for (previous, current) in built.fragments().iter().zip(dataset.fragments().iter()) {
            let previous = previous.deletion_file.as_ref().unwrap();
            let current = current.deletion_file.as_ref().unwrap();
            assert!(previous.inline.is_none() && current.inline.is_none());
            assert_ne!(previous, current);
        }

        assert_ordered_read(
            &dataset,
            |scanner| {
                order_by_ts(scanner.project(&["id", "ts"]).unwrap());
            },
            Expect::Sort {
                reason_prefix: IndexShape::StableRowIdsClaimingAnUpdatedFragment.reason(),
            },
        )
        .await;
    }

    #[tokio::test]

    async fn test_ordered_stable_rows_reuses_one_publication_for_many_segments() {
        let mut dataset = write_stable_fragments(300, 3).await;
        let ids = (0..100).map(|id| [id]).collect::<Vec<_>>();
        let scopes = ids.iter().map(|id| id.as_slice()).collect::<Vec<_>>();
        index_segments(&mut dataset, &btree(), &scopes).await;
        let publication = dataset.manifest_location().path.clone();
        let reads = Arc::new(AtomicUsize::new(0));
        let mut policy = ProxyBackendPolicy::new();
        policy.set_before_policy("count_publication_reads", {
            let reads = reads.clone();
            Arc::new(move |method, path| {
                if method == "get_opts" && path == &publication {
                    reads.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            })
        });
        let policy = Arc::new(Mutex::new(policy));
        let mut store = dataset.table_state.storage.as_ref().clone();
        store.apply_wrapper(&TestBackendWrapper::new(|inner| {
            Arc::new(ProxyBackend::new(inner, policy.clone()))
        }));
        let fresh = DatasetBuilder::load_by_uri(
            Arc::new(crate::session::Session::default()),
            None,
            None,
            dataset.uri().to_owned(),
            None,
            Arc::new(store),
            dataset.table_state.base.clone(),
            dataset.commit_handler(),
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(fresh.load_indices_by_name(INDEX).await.unwrap().len(), 100);
        reads.store(0, Ordering::Relaxed);
        fresh
            .read_transaction_by_version(fresh.version_id())
            .await
            .unwrap()
            .unwrap();
        let transaction_reads = reads.swap(0, Ordering::Relaxed);
        assert_ne!(transaction_reads, 0);

        let configure = |scanner: &mut Scanner| {
            order_by_ts(scanner.project(&["id", "ts"]).unwrap());
        };
        let mut scanner = fresh.scan();
        configure(&mut scanner);
        let plan = scanner.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("OrderedIndexScan: index=ts_idx, segments=100"),
            "{plan}"
        );
        assert_eq!(reads.load(Ordering::Relaxed), transaction_reads, "{plan}");

        let actual = scanner.try_into_batch().await.unwrap();
        let (_, expected) = scan(&fresh, &configure, OrderedIndexMode::Off).await;
        assert_eq!(actual, expected);
    }

    async fn recommit_segment(
        dataset: &mut Dataset,
        segment: IndexMetadata,
        fragments: Option<&[u32]>,
    ) {
        let recommitted = IndexMetadata {
            fragment_bitmap: fragments.map(|fragments| fragments.iter().copied().collect()),
            ..segment.clone()
        };
        let transaction = Transaction::new(
            dataset.version().version,
            Operation::CreateIndex {
                new_indices: vec![recommitted],
                removed_indices: vec![segment],
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();
    }

    #[derive(Debug)]
    enum Segments {
        AppendedAndOptimized,
        OnePerFragment,
        OneEmptiedByDeletes,
        FragmentClaimedTwice,
    }

    #[rstest]
    #[tokio::test]
    async fn test_ordered_read_merges_index_segments(
        #[values(
            Segments::AppendedAndOptimized,
            Segments::OnePerFragment,
            Segments::OneEmptiedByDeletes,
            Segments::FragmentClaimedTwice
        )]
        segments: Segments,
        #[values(true, false)] ascending: bool,
        #[values(true, false)] nulls_first: bool,
        #[values(None, Some("ts BETWEEN 20 AND 80"))] filter: Option<&str>,
    ) {
        let (dataset, count) = match segments {
            Segments::AppendedAndOptimized => {
                let mut dataset = dataset(WriteParams::default()).await;
                let batch = rows(ROWS..ROWS + 30);
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await
                    .unwrap();
                dataset
                    .optimize_indices(&OptimizeOptions::append())
                    .await
                    .unwrap();
                (dataset, 2)
            }
            Segments::OnePerFragment => {
                (segmented_dataset("memory://", &[&[0], &[1], &[2]]).await, 3)
            }
            Segments::OneEmptiedByDeletes => {
                let mut dataset = segmented_dataset("memory://", &[&[0], &[1], &[2]]).await;
                dataset.delete("id >= 200").await.unwrap();
                (dataset, 2)
            }
            Segments::FragmentClaimedTwice => {
                // The commit finds the overlap and recomputes each segment's
                // coverage from its rows, so the scan sees disjoint segments.
                let mut dataset = segmented_dataset("memory://", &[&[0, 1], &[2]]).await;
                let last = dataset
                    .load_indices_by_name(INDEX)
                    .await
                    .unwrap()
                    .into_iter()
                    .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(2))
                    .unwrap();
                recommit_segment(&mut dataset, last, Some(&[1, 2])).await;
                (dataset, 2)
            }
        };
        let ordering = ColumnOrdering {
            ascending,
            nulls_first,
            column_name: "ts".into(),
        };
        let order = SortOptions {
            descending: !ascending,
            nulls_first,
        };
        for (columns, limit, offset) in [(&["v"][..], 7, 0), (&["ts", "v"][..], 5, 4)] {
            let configure = |scanner: &mut Scanner| {
                scanner
                    .project(columns)
                    .unwrap()
                    .order_by(Some(vec![ordering.clone()]))
                    .unwrap()
                    .limit(Some(limit), Some(offset))
                    .unwrap();
                if let Some(filter) = filter {
                    scanner.filter(filter).unwrap();
                }
            };
            let node = format!(
                "OrderedIndexScan: index={INDEX}, segments={count}, order=[ts {order}], fetch={}",
                offset + limit
            );
            let rows = assert_ordered_read(&dataset, configure, Expect::OrderedScan(&node)).await;
            if offset == 0 {
                assert!(rows.num_rows() > 0, "{filter:?} selects live rows");
            }
        }
    }

    #[derive(Debug)]
    enum IndexShape {
        FragmentSubsetOfPartialIndex,
        SegmentWithoutCoverage,
        SegmentWithNewerKeyOverlay,
        BitmapIndex,
        NestedKey,
        LegacyStorage,
        NewerKeyOverlay,
        MissingIndexFiles,
        FullTextSearch { ordered_results: bool },
        StableRowIdsClaimingAnUpdatedFragment,
        StableRowIdsWithNewerKeyOverlay,
        StableRowIdsWithUnindexedFragment,
    }

    impl IndexShape {
        fn reason(&self) -> &'static str {
            match self {
                Self::FragmentSubsetOfPartialIndex => {
                    "column 'ts' cannot be read in key order from an index because the scan reads \
                     a list of 3 fragments that differs from the dataset's 4 fragments"
                }
                Self::SegmentWithoutCoverage => {
                    "index 'ts_idx' on column 'ts' has a segment that records no fragment \
                     coverage, so it cannot prove that it covers the dataset's 3 fragments"
                }
                Self::SegmentWithNewerKeyOverlay | Self::NewerKeyOverlay => {
                    "index 'ts_idx' on column 'ts' cannot be read in key order: Not supported: \
                     ordered index scan cannot read segment"
                }
                Self::BitmapIndex => "column 'id' has no ordered index that this scan can read",
                Self::NestedKey => "order column 's.k' is not a top-level field",
                Self::LegacyStorage => {
                    "column 'ts' cannot be read in key order from an index because the dataset \
                     stores its rows in the legacy file format"
                }
                Self::MissingIndexFiles => {
                    "index 'ts_idx' on column 'ts' cannot be read in key order: "
                }
                Self::FullTextSearch { .. } => {
                    "the scan runs a full-text search, which an ordered index read of column 'ts' \
                     cannot serve"
                }
                Self::StableRowIdsClaimingAnUpdatedFragment
                | Self::StableRowIdsWithNewerKeyOverlay => {
                    "column 'ts' cannot be read in key order \
                     from an index because the build inputs for index 'ts_idx' cannot be verified \
                     on this stable-row-id snapshot"
                }
                Self::StableRowIdsWithUnindexedFragment => {
                    "index 'ts_idx' on column 'ts' covers 3 of the dataset's 4 fragments"
                }
            }
        }
    }

    async fn claim_updated_fragment(covered: bool) -> Dataset {
        let dataset = dataset(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .await;
        let updated = UpdateBuilder::new(Arc::new(dataset))
            .update_where("ts < 10")
            .unwrap()
            .set("v", "v + 1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(updated.rows_updated, 6);
        let mut dataset = Arc::unwrap_or_clone(updated.new_dataset);
        if covered {
            cover_v(&mut dataset).await;
        }
        let fragments = dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        // Reproduce a stale bitmap from disk to test the reader's fallback.
        let mut indices = dataset
            .table_view()
            .to_table()
            .load_index_metadata()
            .await
            .unwrap()
            .as_ref()
            .clone();
        indices
            .iter_mut()
            .find(|index| index.name == INDEX)
            .unwrap()
            .fragment_bitmap = Some(fragments);
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        dataset
    }

    #[rstest]
    #[tokio::test]
    async fn test_ordered_decline_index_shapes(
        #[values(
            IndexShape::FragmentSubsetOfPartialIndex,
            IndexShape::SegmentWithoutCoverage,
            IndexShape::SegmentWithNewerKeyOverlay,
            IndexShape::BitmapIndex,
            IndexShape::NestedKey,
            IndexShape::LegacyStorage,
            IndexShape::NewerKeyOverlay,
            IndexShape::MissingIndexFiles,
            IndexShape::FullTextSearch { ordered_results: true },
            IndexShape::FullTextSearch { ordered_results: false },
            IndexShape::StableRowIdsClaimingAnUpdatedFragment,
            IndexShape::StableRowIdsWithNewerKeyOverlay,
            IndexShape::StableRowIdsWithUnindexedFragment,
        )]
        shape: IndexShape,
        #[values(false, true)] covered: bool,
    ) {
        let mut order_column = "ts";
        let mut full_text_query = None;
        let tempdir = TempStrDir::default();
        let mut dataset = match shape {
            IndexShape::FragmentSubsetOfPartialIndex => {
                let mut dataset = dataset(WriteParams::default()).await;
                let batch = rows(ROWS..ROWS + 30);
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await
                    .unwrap();
                dataset
            }
            IndexShape::SegmentWithoutCoverage => {
                let dataset = segmented_dataset(tempdir.as_str(), &[&[0, 1], &[2]]).await;
                let segment = dataset
                    .load_indices_by_name(INDEX)
                    .await
                    .unwrap()
                    .into_iter()
                    .find(|segment| segment.fragment_bitmap.as_ref().unwrap().contains(2))
                    .unwrap();
                // A commit recomputes a missing bitmap from any segment it can open.
                dataset
                    .table_state
                    .storage
                    .remove_dir_all(dataset.indices_dir().join(segment.uuid.to_string()))
                    .await
                    .unwrap();
                let mut dataset = Dataset::open(tempdir.as_str()).await.unwrap();
                recommit_segment(&mut dataset, segment, None).await;
                dataset
            }
            IndexShape::SegmentWithNewerKeyOverlay => {
                let key_in_fragment_2 = 250;
                overlay(
                    segmented_dataset("memory://", &[&[0, 1], &[2]]).await,
                    "ts",
                    key_in_fragment_2,
                    -1,
                )
                .await
            }
            IndexShape::BitmapIndex => {
                let mut dataset = dataset(WriteParams::default()).await;
                dataset
                    .create_index(
                        &["id"],
                        IndexType::Bitmap,
                        None,
                        &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                        false,
                    )
                    .await
                    .unwrap();
                order_column = "id";
                dataset
            }
            IndexShape::NestedKey => {
                let mut dataset = dataset(WriteParams::default()).await;
                dataset
                    .create_index(&["s.k"], IndexType::BTree, None, &btree(), false)
                    .await
                    .unwrap();
                order_column = "s.k";
                dataset
            }
            IndexShape::LegacyStorage => {
                dataset(WriteParams {
                    data_storage_version: Some(LanceFileVersion::Legacy),
                    ..Default::default()
                })
                .await
            }
            IndexShape::NewerKeyOverlay => {
                overlay(dataset(WriteParams::default()).await, "ts", 150, -1).await
            }
            IndexShape::MissingIndexFiles => {
                let mut dataset = write(tempdir.as_str(), WriteParams::default()).await;
                dataset
                    .create_index(
                        &["ts"],
                        IndexType::BTree,
                        Some(INDEX.into()),
                        &btree(),
                        false,
                    )
                    .await
                    .unwrap();
                let segment = dataset.load_indices_by_name(INDEX).await.unwrap().remove(0);
                dataset
                    .table_state
                    .storage
                    .remove_dir_all(dataset.indices_dir().join(segment.uuid.to_string()))
                    .await
                    .unwrap();
                Dataset::open(tempdir.as_str()).await.unwrap()
            }
            IndexShape::FullTextSearch { ordered_results } => {
                let mut dataset = dataset(WriteParams::default()).await;
                dataset
                    .create_index(
                        &["text"],
                        IndexType::Inverted,
                        None,
                        &InvertedIndexParams::default(),
                        false,
                    )
                    .await
                    .unwrap();
                full_text_query = Some((FullTextSearchQuery::new("even".into()), ordered_results));
                dataset
            }
            IndexShape::StableRowIdsClaimingAnUpdatedFragment => {
                claim_updated_fragment(covered).await
            }
            IndexShape::StableRowIdsWithNewerKeyOverlay => {
                let dataset = dataset(WriteParams {
                    enable_stable_row_ids: true,
                    ..Default::default()
                })
                .await;
                overlay(dataset, "ts", 150, -1).await
            }
            IndexShape::StableRowIdsWithUnindexedFragment => {
                let mut dataset = dataset(WriteParams {
                    enable_stable_row_ids: true,
                    ..Default::default()
                })
                .await;
                let batch = rows(ROWS..ROWS + 30);
                dataset
                    .append(
                        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                        None,
                    )
                    .await
                    .unwrap();
                dataset
            }
        };
        if covered && !matches!(shape, IndexShape::StableRowIdsClaimingAnUpdatedFragment) {
            cover_v(&mut dataset).await;
        }
        let fragments = match shape {
            IndexShape::FragmentSubsetOfPartialIndex => Some(dataset.fragments()[..3].to_vec()),
            _ => None,
        };
        let configure = |scanner: &mut Scanner| {
            scanner
                .project(&["id", "ts"])
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::asc_nulls_last(
                    order_column.into(),
                )]))
                .unwrap()
                .limit(Some(10), None)
                .unwrap();
            if let Some((query, ordered_results)) = &full_text_query {
                scanner
                    .full_text_search(query.clone())
                    .unwrap()
                    .ordered_results(*ordered_results);
            }
            if let Some(fragments) = &fragments {
                scanner.with_fragments(fragments.clone());
            }
        };
        let expect = Expect::Sort {
            reason_prefix: shape.reason(),
        };
        let rows = assert_ordered_read(&dataset, configure, expect).await;
        assert_eq!(rows.num_rows(), 10, "{shape:?}");
    }

    #[tokio::test]
    async fn test_ordered_decline_with_a_partial_index_before_a_full_one() {
        let mut dataset = write("memory://", WriteParams::default()).await;
        let partial = dataset
            .create_index_builder(&["ts"], IndexType::BTree, &btree())
            .name("partial_ts_idx".into())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("partial_ts_idx", "ts", vec![partial])
            .await
            .unwrap();
        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        delete(&mut dataset).await;
        let node = format!("OrderedIndexScan: index={INDEX}, order=[ts ASC NULLS LAST], fetch=10");
        assert_ordered_read(
            &dataset,
            |scanner: &mut Scanner| {
                order_by_ts(scanner);
            },
            Expect::OrderedScan(&node),
        )
        .await;
        let expect = Expect::Sort {
            reason_prefix: "the scan has no limit, so an ordered index read of column 'ts' \
                            could not stop early",
        };
        assert_ordered_read(
            &dataset,
            |scanner: &mut Scanner| {
                order_by_ts(scanner).limit(None, None).unwrap();
            },
            expect,
        )
        .await;
    }

    #[tokio::test]
    async fn sparse_cross_column_top_k_skips_ordering_index_pages() {
        async fn check(
            dataset: &Dataset,
            predicate: &str,
            expected: &[Option<i32>],
            taken: usize,
            offset: Option<i64>,
            batch_size: Option<usize>,
        ) {
            let mut scan = dataset.scan();
            scan.project(&["ts"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                .unwrap()
                .limit(Some(10), offset)
                .unwrap();
            if let Some(batch_size) = batch_size {
                scan.batch_size(batch_size);
            }
            let report = analyze_plan_report(
                scan.create_plan().await.unwrap(),
                LanceExecutionOptions {
                    batch_size,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            assert_eq!(report.outcome, ExecutionOutcome::Complete, "{report:?}");
            let ordered = report
                .operators
                .iter()
                .find(|operator| operator.name == "OrderedIndexScanExec")
                .unwrap_or_else(|| panic!("{predicate}: {}", report.plan));
            let count = |name: &str| {
                ordered
                    .metrics
                    .iter()
                    .filter(|metric| metric.name == name)
                    .map(|metric| match metric.value {
                        ExecutionMetricValue::Count(value) => value,
                        _ => panic!("expected a counter for {name}"),
                    })
                    .sum::<usize>()
            };
            assert_eq!(count("pages_loaded"), 0, "{}", report.plan);
            assert_eq!(count("rows_scanned"), 0, "{}", report.plan);
            assert_eq!(count("sparse_take_rows"), taken, "{}", report.plan);
            assert!(
                count("output_rows") <= (10 + offset.unwrap_or(0)) as usize,
                "{}",
                report.plan
            );
            let actual = scan.try_into_batch().await.unwrap();
            let baseline = scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(actual, baseline, "{predicate}");
            assert_eq!(
                actual["ts"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .iter()
                    .collect::<Vec<_>>(),
                expected,
            );
        }

        let batch = arrow_array::record_batch!(
            ("ts", Int32, (0..256).map(Some).collect::<Vec<_>>()),
            (
                "cat",
                Int32,
                (0..256)
                    .map(|i| match i {
                        0 => 1,
                        1..=11 => 3,
                        12..=24 => 4,
                        64 => 5,
                        65 | 128 => 6,
                        _ => 0,
                    })
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let index_params = btree().with_params(&BTreeParameters {
            zone_size: Some(32),
            ..Default::default()
        });
        dataset
            .create_index(&["ts"], IndexType::BTree, None, &index_params, false)
            .await
            .unwrap();
        dataset
            .create_index(
                &["cat"],
                IndexType::Bitmap,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let top_ten = (2..=11).rev().map(Some).collect::<Vec<_>>();
        check(&dataset, "cat = 3", &top_ten, 11, None, None).await;
        let page = (13..=22).rev().map(Some).collect::<Vec<_>>();
        check(&dataset, "cat = 4", &page, 13, Some(2), Some(4)).await;
        check(&dataset, "cat = 2", &[], 0, None, None).await;
        check(&dataset, "cat = 1", &[Some(0)], 1, None, None).await;
        check(&dataset, "cat = 1 AND ts > 0", &[], 1, None, None).await;

        // Removing a whole fragment leaves its addresses in both indices.
        dataset.delete("ts >= 64 AND ts < 128").await.unwrap();
        assert!(!dataset.fragment_bitmap().contains(1));
        check(&dataset, "cat = 5", &[], 0, None, None).await;
        check(&dataset, "cat = 6", &[Some(128)], 1, None, None).await;

        let extra = arrow_array::record_batch!(
            ("ts", Int32, [Some(300), None, Some(400), Some(350)]),
            ("cat", Int32, [1, 1, 2, 3])
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                None,
            )
            .await
            .unwrap();
        let merged_top_ten = std::iter::once(Some(350))
            .chain(top_ten.into_iter().take(9))
            .collect::<Vec<_>>();
        check(&dataset, "cat = 3", &merged_top_ten, 11, None, None).await;
        check(
            &dataset,
            "cat = 1",
            &[Some(300), Some(0), None],
            1,
            None,
            None,
        )
        .await;
        check(&dataset, "cat = 2", &[Some(400)], 0, None, None).await;
        dataset.delete("ts = 0").await.unwrap();
        check(&dataset, "cat = 1", &[Some(300), None], 1, None, None).await;
    }

    fn metric_count(plan: &str, name: &str) -> Option<usize> {
        let prefix = format!("{name}=");
        let idx = plan.find(&prefix)?;
        let rest = &plan[idx + prefix.len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    }

    #[tokio::test]
    async fn adaptive_ordered_filter_handles_dense_types_compounds_and_unbounded_scans() {
        // 8192 rows across 8 fragments with zone_size=32 -> 256 B-tree pages per column.
        // - cat = 7 (~58% = ~148 pages), cat = 8 (~33% = ~85 pages), cat = 9 (1 row), NULL (~7.7%)
        // - tag = "hot" (~74% = ~190 pages), "cold" (~20%), NULL (~5.8%)
        let n = 8192_i64;
        let ts_vals: Vec<Option<i64>> = (0..n).map(Some).collect();
        let cat_vals: Vec<Option<i64>> = (0..n)
            .map(|i| {
                if i == 12 {
                    Some(9)
                } else if i % 13 == 0 {
                    None
                } else if i % 3 == 1 {
                    Some(8)
                } else {
                    Some(7)
                }
            })
            .collect();
        let tag_vals: Vec<Option<&str>> = (0..n)
            .map(|i| {
                if i % 17 == 0 {
                    None
                } else if i % 5 == 0 {
                    Some("cold")
                } else {
                    Some("hot")
                }
            })
            .collect();

        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, true),
            Field::new("cat", DataType::Int64, true),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ts_vals)),
                Arc::new(Int64Array::from(cat_vals)),
                Arc::new(StringArray::from(tag_vals)),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                session: Some(Arc::new(crate::session::Session::new(
                    0,
                    16 << 20,
                    Default::default(),
                ))),
                max_rows_per_file: 1024,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(32),
            ..Default::default()
        });
        for field in ["ts", "cat", "tag"] {
            dataset
                .create_index(&[field], IndexType::BTree, None, &params, false)
                .await
                .unwrap();
        }
        dataset.delete("ts = 7500 OR ts = 7499").await.unwrap();

        let cases = [
            // Unbounded on ordering column (no ts range predicate) in both directions.
            (
                "cat = 7",
                true,
                10_i64,
                Some(2_i64),
                "prefix_hits=1",
                Some(256),
            ),
            ("cat = 7", false, 10, Some(2), "prefix_hits=1", Some(256)),
            // Bounded range and short exhausted range.
            (
                "cat = 7 AND ts BETWEEN 20 AND 7500",
                true,
                10,
                Some(2),
                "prefix_hits=1",
                Some(256),
            ),
            (
                "cat = 7 AND ts BETWEEN 7480 AND 7486",
                true,
                10,
                Some(2),
                "prefix_hits=1",
                Some(256),
            ),
            // Non-Int64 Utf8 equality and LIKE prefix.
            ("tag = 'hot'", true, 10, Some(0), "prefix_hits=1", Some(256)),
            (
                "tag LIKE 'ho%'",
                true,
                10,
                Some(0),
                "prefix_hits=1",
                Some(256),
            ),
            // IsIn, 3VL NOT (with NULLs), AND of two B-trees, OR of B-trees.
            (
                "cat IN (7, 8)",
                true,
                10,
                Some(1),
                "prefix_hits=1",
                Some(256),
            ),
            (
                "NOT (cat = 8)",
                true,
                10,
                Some(2),
                "prefix_hits=1",
                Some(256),
            ),
            (
                "cat = 7 AND tag = 'hot'",
                true,
                10,
                Some(2),
                "prefix_hits=1",
                Some(256),
            ),
            (
                "cat = 7 OR cat = 9",
                true,
                10,
                Some(0),
                "prefix_hits=1",
                Some(256),
            ),
            // Larger fetch beyond 16 still benefits when selectivity is high.
            ("cat = 7", true, 40, Some(2), "prefix_hits=1", Some(256)),
            // Sparse equality still uses the sparse take-and-sort fast path.
            (
                "cat = 9 AND ts BETWEEN 0 AND 8191",
                true,
                10,
                Some(0),
                "sparse_take_rows=1",
                None,
            ),
        ];

        for (predicate, reverse, limit, offset, expected_metric, max_prefix_rows) in cases {
            let order = if reverse {
                ColumnOrdering::desc_nulls_last("ts".into())
            } else {
                ColumnOrdering::asc_nulls_last("ts".into())
            };
            let mut scan = dataset.scan();
            scan.project(&["ts"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .order_by(Some(vec![order]))
                .unwrap()
                .limit(Some(limit), offset)
                .unwrap()
                .batch_size(4);
            let plan = scan.analyze_plan().await.unwrap();
            assert!(plan.contains(expected_metric), "{predicate}: {plan}");
            if let Some(cap) = max_prefix_rows {
                let probed = metric_count(&plan, "prefix_rows").unwrap_or(usize::MAX);
                assert!(
                    probed <= cap,
                    "{predicate}: expected prefix_rows <= {cap}, got {probed}\n{plan}"
                );
            }
            let actual = scan.try_into_batch().await.unwrap();
            let baseline = scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(actual, baseline, "{predicate}");
        }

        // Filter referencing only the ordering column executes with zero TakeBuilder calls.
        let mut zero_take = dataset.scan();
        zero_take
            .project(&["ts"])
            .unwrap()
            .filter("ts <= 3000 OR ts >= 6000")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), Some(2))
            .unwrap();
        let zero_plan = zero_take.analyze_plan().await.unwrap();
        assert!(
            zero_plan.contains("prefix_hits=1")
                && metric_count(&zero_plan, "prefix_batches").unwrap_or(0) == 0,
            "order-column-only filter should not issue takes: {zero_plan}"
        );
        let zero_actual = zero_take.try_into_batch().await.unwrap();
        let zero_baseline = zero_take
            .ordered_index(OrderedIndexMode::Off)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(zero_actual, zero_baseline);

        // Required mode keeps the deterministic mask path.
        let mut required = dataset.scan();
        required
            .project(&["ts"])
            .unwrap()
            .filter("cat = 7")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap()
            .ordered_index(OrderedIndexMode::Required);
        let req_plan = required.analyze_plan().await.unwrap();
        assert!(
            req_plan.contains("OrderedIndexScan") && !req_plan.contains("prefix_rows"),
            "{req_plan}"
        );
    }

    #[tokio::test]
    async fn adaptive_ordered_filter_stateful_continuation_avoids_rescan_on_miss_and_partial_hit() {
        // Key 7 dominates 0..7500, is absent on 7500..8189 (689-row gap), and
        // reappears for 3 rows at the very tail (8189..8192).
        let n = 8192_i64;
        let batch = arrow_array::record_batch!(
            ("ts", Int64, (0..n).map(Some).collect::<Vec<_>>()),
            (
                "cat",
                Int64,
                (0..n)
                    .map(|i| {
                        if i >= 8189 {
                            Some(7)
                        } else if i >= 7500 {
                            Some(8)
                        } else if i % 13 == 0 {
                            None
                        } else {
                            Some(7)
                        }
                    })
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                session: Some(Arc::new(crate::session::Session::new(
                    0,
                    16 << 20,
                    Default::default(),
                ))),
                max_rows_per_file: 1024,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(32),
            ..Default::default()
        });
        for field in ["ts", "cat"] {
            dataset
                .create_index(&[field], IndexType::BTree, None, &params, false)
                .await
                .unwrap();
        }

        // Case A: pure miss at tail (ts <= 8188 has 689 consecutive non-matches)
        // bails out after a single probe batch.
        // Case B: partial hit at tail (3 matches at 8191..=8189 followed by
        // 689-row gap) also bails out after a single probe batch while retaining
        // its 3 confirmed matches.
        for (predicate, max_prefix_rows) in [
            ("cat = 7 AND ts BETWEEN 20 AND 8188", 256_usize),
            ("cat = 7 AND ts BETWEEN 20 AND 8191", 256_usize),
        ] {
            let mut auto_scan = dataset.scan();
            auto_scan
                .project(&["ts"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                .unwrap()
                .limit(Some(10), Some(2))
                .unwrap();
            let auto_plan = auto_scan.analyze_plan().await.unwrap();
            assert!(
                auto_plan.contains("prefix_fallbacks=1")
                    && metric_count(&auto_plan, "prefix_batches") == Some(1),
                "{predicate}: expected single-batch fallback\n{auto_plan}"
            );
            let probed = metric_count(&auto_plan, "prefix_rows").unwrap();
            assert!(
                probed <= max_prefix_rows,
                "{predicate}: expected early bailout <= {max_prefix_rows}, got {probed}\n{auto_plan}"
            );

            let mut req_scan = dataset.scan();
            req_scan
                .project(&["ts"])
                .unwrap()
                .filter(predicate)
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                .unwrap()
                .limit(Some(10), Some(2))
                .unwrap()
                .ordered_index(OrderedIndexMode::Required);
            let req_plan = req_scan.analyze_plan().await.unwrap();

            // Stateful continuation resumes from the exact in-page cursor without
            // re-scanning probed rows or re-loading B-tree pages.
            assert_eq!(
                metric_count(&auto_plan, "rows_scanned"),
                metric_count(&req_plan, "rows_scanned"),
                "{predicate}: stateful continuation must not re-scan rows\nAUTO:\n{auto_plan}\nREQ:\n{req_plan}"
            );
            assert_eq!(
                metric_count(&auto_plan, "pages_loaded"),
                metric_count(&req_plan, "pages_loaded"),
                "{predicate}: stateful continuation must not re-load B-tree pages\nAUTO:\n{auto_plan}\nREQ:\n{req_plan}"
            );

            let actual = auto_scan.try_into_batch().await.unwrap();
            let baseline = auto_scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(actual, baseline, "{predicate}");
        }
    }

    #[tokio::test]
    async fn adaptive_ordered_filter_declines_low_relative_selectivity_despite_many_pages() {
        // 8192 rows with zone_size=2 -> 4096 total B-tree pages.
        // Key 1 covers 65 full pages (>= MIN_UNCACHED_PAGES_LOCAL=64), but its
        // relative selectivity is only ~1.6%, so expected_rows >> max_probe_rows / 2.
        let n = 8192_i64;
        let batch = arrow_array::record_batch!(
            ("ts", Int64, (0..n).map(Some).collect::<Vec<_>>()),
            (
                "cat",
                Int64,
                (0..n)
                    .map(|i| if i < 130 { Some(1) } else { Some(i) })
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                session: Some(Arc::new(crate::session::Session::new(
                    0,
                    16 << 20,
                    Default::default(),
                ))),
                max_rows_per_file: 2048,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(2),
            ..Default::default()
        });
        for field in ["ts", "cat"] {
            dataset
                .create_index(&[field], IndexType::BTree, None, &params, false)
                .await
                .unwrap();
        }

        let mut scan = dataset.scan();
        scan.project(&["ts"])
            .unwrap()
            .filter("cat = 1")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), Some(0))
            .unwrap();
        let plan = scan.analyze_plan().await.unwrap();
        assert!(
            plan.contains("OrderedIndexScan")
                && !plan.contains("prefix_rows")
                && metric_count(&plan, "indices_loaded") == Some(1),
            "low relative selectivity should skip probing without reopening the filter index: {plan}"
        );
        let actual = scan.try_into_batch().await.unwrap();
        let baseline = scan
            .ordered_index(OrderedIndexMode::Off)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(actual, baseline);
    }

    #[tokio::test]
    async fn adaptive_ordered_filter_multi_segment_ties_fallback_and_unindexed_fragments() {
        let n = 6144_i64;
        let batch = arrow_array::record_batch!(
            ("ts", Int64, (0..n).map(Some).collect::<Vec<_>>()),
            (
                "cat",
                Int64,
                (0..n)
                    .map(|i| if i >= 5600 { Some(8) } else { Some(7) })
                    .collect::<Vec<_>>()
            )
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                session: Some(Arc::new(crate::session::Session::new(
                    0,
                    16 << 20,
                    Default::default(),
                ))),
                max_rows_per_file: 1024,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = btree().with_params(&BTreeParameters {
            zone_size: Some(32),
            ..Default::default()
        });
        for field in ["ts", "cat"] {
            dataset
                .create_index(&[field], IndexType::BTree, None, &params, false)
                .await
                .unwrap();
        }

        // Append a second indexed segment with ties longer than the probe batch
        // plus trailing non-matches so both hit and fallback exercise segments=2.
        let extra_ts: Vec<Option<i64>> = (0..120)
            .map(|_| Some(5598))
            .chain((6144..6400).map(Some))
            .collect();
        let extra_cat: Vec<Option<i64>> = (0..120)
            .map(|_| Some(7))
            .chain((6144..6400).map(|_| Some(8)))
            .collect();
        let extra =
            arrow_array::record_batch!(("ts", Int64, extra_ts), ("cat", Int64, extra_cat)).unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // 1. Multi-segment hit across ties > initial probe batch.
        let mut hit_scan = dataset.scan();
        hit_scan
            .project(&["cat", "ts"])
            .unwrap()
            .filter("cat = 7 AND ts BETWEEN 20 AND 5599")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), Some(0))
            .unwrap();
        let hit_plan = hit_scan.analyze_plan().await.unwrap();
        assert!(
            hit_plan.contains("segments=2") && hit_plan.contains("prefix_hits=1"),
            "{hit_plan}"
        );
        assert_eq!(
            hit_scan.try_into_batch().await.unwrap(),
            hit_scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap()
        );

        // 2. Multi-segment fallback with stateful continuation across segments=2.
        let mut fb_scan = dataset.scan();
        fb_scan
            .project(&["cat", "ts"])
            .unwrap()
            .filter("cat = 7")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), Some(2))
            .unwrap();
        let fb_plan = fb_scan.analyze_plan().await.unwrap();
        assert!(
            fb_plan.contains("segments=2")
                && fb_plan.contains("prefix_fallbacks=1")
                && metric_count(&fb_plan, "indices_loaded") == Some(2),
            "{fb_plan}"
        );
        assert_eq!(
            fb_scan.try_into_batch().await.unwrap(),
            fb_scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap()
        );

        // 3. Unindexed fragment merged via extra_sorted_inputs alongside adaptive indexed probe.
        let unindexed = arrow_array::record_batch!(
            ("ts", Int64, [Some(5599), Some(5598), Some(5600)]),
            ("cat", Int64, [Some(8), Some(7), Some(7)])
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(unindexed.clone())], unindexed.schema()),
                None,
            )
            .await
            .unwrap();

        let mut merged_scan = dataset.scan();
        merged_scan
            .project(&["cat", "ts"])
            .unwrap()
            .filter("cat = 7 AND ts BETWEEN 20 AND 5600")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), Some(0))
            .unwrap();
        let merged_plan = merged_scan.analyze_plan().await.unwrap();
        assert!(merged_plan.contains("prefix_hits=1"), "{merged_plan}");
        assert_eq!(
            merged_scan.try_into_batch().await.unwrap(),
            merged_scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn adaptive_ordered_filter_remote_cloud_scatter_gate_aborts_before_take() {
        // 4608 rows across 36 fragments (128 rows/fragment), zone_size=3 -> 1536 pages.
        // Key 7 spans ~1228 covered pages (>= MIN_UNCACHED_PAGES_REMOTE=1024),
        // giving max_remote_frag_reads = 1228 / 128 = 9.
        let n = 4608_usize;

        for (scattered, expect_hit) in [(true, false), (false, true)] {
            let dir = TempStrDir::default();
            let uri = format!("file-object-store://{}", dir.as_str());
            let ts_vals: Vec<Option<i64>> = (0..n)
                .map(|i| {
                    if scattered {
                        // Distribute the highest timestamps evenly across all 36 fragments.
                        let frag = i / 128;
                        let offset = i % 128;
                        Some((offset * 36 + frag) as i64)
                    } else {
                        // Time-clustered append order: newest rows live in the last fragment.
                        Some(i as i64)
                    }
                })
                .collect();
            let cat_vals: Vec<Option<i64>> = (0..n)
                .map(|i| if i % 5 == 0 { Some(8) } else { Some(7) })
                .collect();
            let batch =
                arrow_array::record_batch!(("ts", Int64, ts_vals), ("cat", Int64, cat_vals))
                    .unwrap();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                &uri,
                Some(WriteParams {
                    session: Some(Arc::new(crate::session::Session::new(
                        0,
                        16 << 20,
                        Default::default(),
                    ))),
                    max_rows_per_file: 128,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            assert!(dataset.table_state.storage.is_cloud());
            let params = btree().with_params(&BTreeParameters {
                zone_size: Some(3),
                ..Default::default()
            });
            for field in ["ts", "cat"] {
                dataset
                    .create_index(&[field], IndexType::BTree, None, &params, false)
                    .await
                    .unwrap();
            }

            let mut scan = dataset.scan();
            scan.project(&["ts"])
                .unwrap()
                .filter("cat = 7")
                .unwrap()
                .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                .unwrap()
                .limit(Some(10), Some(0))
                .unwrap();
            let plan = scan.analyze_plan().await.unwrap();
            if expect_hit {
                assert!(
                    plan.contains("prefix_hits=1")
                        && metric_count(&plan, "prefix_batches") == Some(1),
                    "clustered remote store should probe in 1 batch: {plan}"
                );
            } else {
                assert!(
                    plan.contains("prefix_fallbacks=1")
                        && metric_count(&plan, "prefix_batches").unwrap_or(0) == 0
                        && metric_count(&plan, "prefix_rows").unwrap_or(0) == 0
                        && metric_count(&plan, "indices_loaded") == Some(1),
                    "scattered remote store should abort before issuing any Take and reuse the preloaded index: {plan}"
                );
            }
            let actual = scan.try_into_batch().await.unwrap();
            let baseline = scan
                .ordered_index(OrderedIndexMode::Off)
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(actual, baseline, "scattered={scattered}");

            // When scatter bailout rejects a short final batch that already
            // reached upstream EOF, buffered candidates must still flow through
            // mask continuation instead of being dropped as exhausted.
            if scattered {
                for (predicate, expect_full_limit) in [
                    ("cat = 7 AND ts BETWEEN 4588 AND 4607", true),
                    ("cat = 7 AND ts BETWEEN 4598 AND 4607", false),
                ] {
                    let mut short_scan = dataset.scan();
                    short_scan
                        .project(&["ts"])
                        .unwrap()
                        .filter(predicate)
                        .unwrap()
                        .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                        .unwrap()
                        .limit(Some(10), Some(0))
                        .unwrap();
                    let short_plan = short_scan.analyze_plan().await.unwrap();
                    assert!(
                        short_plan.contains("prefix_fallbacks=1")
                            && metric_count(&short_plan, "prefix_batches").unwrap_or(0) == 0
                            && metric_count(&short_plan, "prefix_rows").unwrap_or(0) == 0
                            && metric_count(&short_plan, "indices_loaded") == Some(1),
                        "{predicate}: short final scattered batch must fall back to mask continuation without issuing takes: {short_plan}"
                    );
                    let short_actual = short_scan.try_into_batch().await.unwrap();
                    let short_expected = short_scan
                        .ordered_index(OrderedIndexMode::Off)
                        .try_into_batch()
                        .await
                        .unwrap();
                    if expect_full_limit {
                        assert_eq!(short_expected.num_rows(), 10, "{predicate}");
                    } else {
                        assert!(
                            short_expected.num_rows() > 0 && short_expected.num_rows() < 10,
                            "{predicate}: expected partial match count, got {}",
                            short_expected.num_rows()
                        );
                    }
                    assert_eq!(short_actual, short_expected, "{predicate}");
                }
            }

            // Verify cloud 2-hit ski-rental warming & warm page-cache reuse:
            // on a 32 MiB cache where the ~1228 pages fit inside capacity/2,
            // query 1 probes for immediate O(1) speedup, query 2 warms the
            // in-memory page cache once, and query 3 reuses warm RAM pages
            // (`uncached_io_pages == 0`) with zero remote probe Takes.
            if !scattered {
                let warm_ds = crate::dataset::builder::DatasetBuilder::from_uri(&uri)
                    .with_session(Arc::new(crate::session::Session::new(
                        32 << 20,
                        16 << 20,
                        Default::default(),
                    )))
                    .load()
                    .await
                    .unwrap();
                let run_auto_plan = || {
                    let mut s = warm_ds.scan();
                    s.project(&["ts"])
                        .unwrap()
                        .filter("cat = 7")
                        .unwrap()
                        .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
                        .unwrap()
                        .limit(Some(10), Some(0))
                        .unwrap()
                        .ordered_index(OrderedIndexMode::Auto);
                    s
                };
                let first_plan = run_auto_plan().analyze_plan().await.unwrap();
                assert!(
                    first_plan.contains("prefix_hits=1"),
                    "first cold-filter cloud query should probe: {first_plan}"
                );
                let second_plan = run_auto_plan().analyze_plan().await.unwrap();
                assert!(
                    second_plan.contains("OrderedIndexScan")
                        && !second_plan.contains("prefix_rows"),
                    "second repeated cloud query that fits in cache should warm RAM pages: {second_plan}"
                );
                let third_plan = run_auto_plan().analyze_plan().await.unwrap();
                assert!(
                    third_plan.contains("OrderedIndexScan") && !third_plan.contains("prefix_rows"),
                    "warm per-page index cache on cloud storage should skip remote probing: {third_plan}"
                );
                assert_eq!(run_auto_plan().try_into_batch().await.unwrap(), baseline);
            }
        }
    }

    #[tokio::test]
    async fn test_btree_ordered_scan_cross_column_filters_and_unindexed_fragments() {
        let n = 3_000usize;
        let mut ts: Vec<Option<i64>> = Vec::with_capacity(n);
        let mut cat: Vec<i32> = Vec::with_capacity(n);
        let mut ids: Vec<String> = Vec::with_capacity(n);
        for i in 0..n {
            if i % 100 == 0 {
                ts.push(None);
            } else {
                ts.push(Some(((i * 7919) % 50_000) as i64));
            }
            cat.push((i % 10) as i32);
            ids.push(format!("row_{i:06}"));
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, true),
            Field::new("cat", DataType::Int32, false),
            Field::new("id", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ts)),
                Arc::new(Int32Array::from(cat)),
                Arc::new(StringArray::from(ids)),
            ],
        )
        .unwrap();

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1000,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        dataset
            .create_index(
                &["ts"],
                IndexType::BTree,
                Some(INDEX.into()),
                &btree(),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["cat"],
                IndexType::Bitmap,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        // 1. Cross-column exact scalar index filter (cat = 3 via Bitmap) + ORDER BY ts DESC
        let ord_desc = ColumnOrdering::desc_nulls_last("ts".to_string());
        let mut fast = dataset.scan();
        fast.project(&["ts", "cat", "id"])
            .unwrap()
            .filter("cat = 3")
            .unwrap()
            .order_by(Some(vec![ord_desc.clone()]))
            .unwrap()
            .limit(Some(10), Some(0))
            .unwrap();
        let plan_str = fast.explain_plan(false).await.unwrap();
        assert!(
            plan_str.contains("OrderedIndexScan") && !plan_str.contains("SortExec"),
            "{plan_str}"
        );
        let fast_batch = fast.try_into_batch().await.unwrap();

        let mut slow = dataset.scan();
        slow.ordered_index(OrderedIndexMode::Off)
            .project(&["ts", "cat", "id"])
            .unwrap()
            .filter("cat = 3")
            .unwrap()
            .order_by(Some(vec![ord_desc.clone()]))
            .unwrap()
            .limit(Some(10), Some(0))
            .unwrap();
        let slow_batch = slow.try_into_batch().await.unwrap();
        assert_eq!(&fast_batch["ts"], &slow_batch["ts"]);
        assert_eq!(&fast_batch["cat"], &slow_batch["cat"]);

        let mut filter_plan = fast.create_filter_plan(true, None, None).await.unwrap();
        let cursor_plan = fast
            .try_ordered_read_unbounded(
                std::slice::from_ref(&ord_desc),
                &mut filter_plan,
                Some(datafusion::common::ScalarValue::Int64(Some(30_000))),
            )
            .await;
        assert!(matches!(
            cursor_plan,
            Err(OrderedIndexDecline::ResidualFilter { .. })
        ));

        // 2. Conjunctive same-column Range + cross-column Bitmap filter (prunes B-tree pages + filters)
        let mut conj_fast = dataset.scan();
        conj_fast
            .project(&["ts", "cat", "id"])
            .unwrap()
            .filter("ts >= 10000 AND ts <= 30000 AND cat = 3")
            .unwrap()
            .order_by(Some(vec![ord_desc.clone()]))
            .unwrap()
            .limit(Some(10), Some(2))
            .unwrap();
        let conj_plan = conj_fast.explain_plan(false).await.unwrap();
        assert!(
            conj_plan.contains("OrderedIndexScan")
                && conj_plan.contains("query=")
                && conj_plan.contains("filter=")
                && !conj_plan.contains("SortExec"),
            "{conj_plan}"
        );
        let conj_fast_batch = conj_fast.try_into_batch().await.unwrap();
        let mut conj_slow = dataset.scan();
        conj_slow
            .ordered_index(OrderedIndexMode::Off)
            .project(&["ts", "cat", "id"])
            .unwrap()
            .filter("ts >= 10000 AND ts <= 30000 AND cat = 3")
            .unwrap()
            .order_by(Some(vec![ord_desc]))
            .unwrap()
            .limit(Some(10), Some(2))
            .unwrap();
        let conj_slow_batch = conj_slow.try_into_batch().await.unwrap();
        assert_eq!(&conj_fast_batch["ts"], &conj_slow_batch["ts"]);
        assert_eq!(&conj_fast_batch["cat"], &conj_slow_batch["cat"]);

        // 3. Deletions + newly appended unindexed fragment (with new global max, min, and NULL)
        dataset.delete("ts >= 49500").await.unwrap();
        let extra = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![Some(99_999), Some(-10), None])),
                Arc::new(Int32Array::from(vec![3, 3, 4])),
                Arc::new(StringArray::from(vec!["new_max", "new_min", "new_null"])),
            ],
        )
        .unwrap();
        dataset
            .append(RecordBatchIterator::new(vec![Ok(extra)], schema), None)
            .await
            .unwrap();

        let cursor_scan = dataset.scan();
        let mut filter_plan = cursor_scan
            .create_filter_plan(true, None, None)
            .await
            .unwrap();
        let cursor_plan = cursor_scan
            .try_ordered_read_unbounded(
                &[ColumnOrdering::desc_nulls_last("ts".to_string())],
                &mut filter_plan,
                Some(datafusion::common::ScalarValue::Int64(Some(30_000))),
            )
            .await;
        assert!(matches!(
            cursor_plan,
            Err(OrderedIndexDecline::PartialCoverage { .. })
        ));

        for ord in [
            ColumnOrdering::desc_nulls_last("ts".to_string()),
            ColumnOrdering::asc_nulls_first("ts".to_string()),
            ColumnOrdering::asc_nulls_last("ts".to_string()),
        ] {
            for filter in [None, Some("cat = 3")] {
                let mut fast = dataset.scan();
                fast.project(&["ts", "id"])
                    .unwrap()
                    .order_by(Some(vec![ord.clone()]))
                    .unwrap()
                    .limit(Some(12), Some(0))
                    .unwrap();
                if let Some(f) = filter {
                    fast.filter(f).unwrap();
                }
                let plan_str = fast.explain_plan(false).await.unwrap();
                assert!(plan_str.contains("OrderedIndexScan"), "{plan_str}");
                let fast_batch = fast.try_into_batch().await.unwrap();

                let mut slow = dataset.scan();
                slow.ordered_index(OrderedIndexMode::Off)
                    .project(&["ts", "id"])
                    .unwrap()
                    .order_by(Some(vec![ord.clone()]))
                    .unwrap()
                    .limit(Some(12), Some(0))
                    .unwrap();
                if let Some(f) = filter {
                    slow.filter(f).unwrap();
                }
                let slow_batch = slow.try_into_batch().await.unwrap();
                assert_eq!(
                    &fast_batch["ts"], &slow_batch["ts"],
                    "mismatch with deletions + unindexed fragment for {ord:?} filter={filter:?}"
                );
            }
        }
    }
}
