// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::DataType;
use datafusion::common::{DFSchema, tree_node::TreeNode};
use datafusion_expr::{Expr, ExprSchemable};
use lance_datafusion::planner::Planner;
use lance_index::{
    metrics::NoOpMetricsCollector,
    prefilter::PreFilter,
    scalar::BuiltinIndexType,
    scalar::expression::{ScalarIndexExpr, ScalarIndexLoader, create_filter_plan},
};
use lance_select::{IndexExprResult, MaskDomain, RowAddrMask, RowAddrTreeMap};
use lance_table::format::{Fragment, index_details_are_row_addrs};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::index::DatasetIndexExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::scalar::{IndexDetails, fetch_index_details};
use crate::index::visibility::IndexVisibility;
use crate::io::exec::scalar_index::{
    ScalarIndexExec, ScopedScalarIndexLoader, finalize_to_row_addrs,
};
use crate::{Dataset, Error, Result};

/// Proof that a scalar mask exactly evaluates a predicate within the requested
/// fragment and segment scope.
#[derive(Debug)]
pub enum ExactScalarEval {
    /// An address-domain mask selecting only live rows for which the predicate
    /// evaluates to `TRUE`.
    Exact {
        mask: Arc<RowAddrMask>,
        domain: MaskDomain,
    },
    /// The predicate cannot be answered solely by the scoped scalar indices;
    /// callers must evaluate the complete predicate against current row data.
    RequiresResidual { reason: &'static str },
}

/// Evaluate a resolved filter expression using only exact scalar indices over
/// `scope_fragments` (or the entire snapshot when `None`).
///
/// The returned mask is always in [`MaskDomain::RowAddress`], even on datasets
/// with stable row IDs enabled. Floating-point comparisons are normalized by
/// the shared planner before exactness is checked.
pub async fn evaluate_exact_scalar_filter(
    dataset: &Arc<Dataset>,
    expr: &Expr,
    scope_fragments: Option<&RoaringBitmap>,
    ignored_scalar_index_names: &[String],
) -> Result<ExactScalarEval> {
    evaluate_scoped_exact_scalar_filter(
        dataset,
        expr,
        scope_fragments,
        ignored_scalar_index_names,
        None,
    )
    .await
}

/// Check index exactness, fragment coverage, and overlay freshness for `expr`
/// without reading scalar index postings, using the same floating-point
/// normalization as execution.
pub async fn can_evaluate_exact_scalar_filter(dataset: &Arc<Dataset>, expr: &Expr) -> Result<bool> {
    Ok(plan_exact_scalar_filter(dataset, expr, None, &[], None)
        .await?
        .is_ok())
}

/// Evaluate a resolved filter expression using only the named scalar segment
/// UUIDs within `scope_fragments`.
///
/// If any scalar index required by `expr` has an unselected segment overlapping
/// `scope_fragments`, lacks complete fragment coverage, contains overlay-stale
/// rows, or returns an uncertain index result, returns
/// [`ExactScalarEval::RequiresResidual`] with an explicit reason.
pub async fn evaluate_scoped_exact_scalar_filter(
    dataset: &Arc<Dataset>,
    expr: &Expr,
    scope_fragments: Option<&RoaringBitmap>,
    ignored_scalar_index_names: &[String],
    segment_uuids: Option<&HashSet<Uuid>>,
) -> Result<ExactScalarEval> {
    let (index_expr, scope) = match plan_exact_scalar_filter(
        dataset,
        expr,
        scope_fragments,
        ignored_scalar_index_names,
        segment_uuids,
    )
    .await?
    {
        Ok(plan) => plan,
        Err(reason) => return Ok(ExactScalarEval::RequiresResidual { reason }),
    };

    if scope.is_empty() {
        return Ok(ExactScalarEval::Exact {
            mask: Arc::new(RowAddrMask::allow_nothing()),
            domain: MaskDomain::RowAddress,
        });
    }

    let loader =
        ScopedScalarIndexLoader::for_expr(&index_expr, dataset, scope_fragments, segment_uuids)
            .await?;
    let result = index_expr
        .evaluate_nullable(&loader, &NoOpMetricsCollector)
        .await?;
    if !result.is_exact() {
        return Ok(ExactScalarEval::RequiresResidual {
            reason: "scalar index search returned an uncertain result",
        });
    }
    let result = match result.domain {
        MaskDomain::RowAddress => result,
        MaskDomain::RowId => dataset.row_id_result_to_row_addrs(result).await?,
    };
    Ok(ExactScalarEval::Exact {
        mask: restrict_scalar_mask(dataset, scope, result.drop_nulls().lower).await?,
        domain: MaskDomain::RowAddress,
    })
}

/// Evaluate a resolved predicate over assigned segments of one logical scalar index.
///
/// The returned pair contains full-predicate bounds and the fragments for which
/// evaluation coverage was established. Single-key B-tree, Bitmap, and
/// LabelList indices are supported when the complete predicate has an exact
/// native index plan. LabelList requires format version 1 or newer (with
/// list-null metadata) and supports exact list-membership predicates rather
/// than whole-list equality. ZoneMap, BloomFilter, and NGram indices are also
/// supported with conservative bounds: supported pruning predicates and mixed
/// conjuncts return `AtMost` live candidates with `evaluated_fragments == scope`
/// (requiring residual evaluation), while standalone `IS NULL` (and ZoneMap
/// `IS NOT NULL`) without residual conjuncts stay exact when the index stores
/// a null bitmap, and absent NGram trigrams return exact-empty.
/// Fm supports exact positive `contains` for nonempty patterns without NUL or
/// ASCII space. Space-containing patterns return conservative candidates because
/// indexing replaces NUL with space. Empty/NUL patterns and negation require
/// residual evaluation. Segments needing unsupported tagged fragment-reuse
/// translation are excluded by the existing query-visible segment planner.
/// RTree supports the native positive spatial relations as bbox candidates
/// requiring residual evaluation, and standalone `IS NULL` as exact membership
/// when coverage is complete. Negation remains unsupported. Version-aware
/// loading and existing FRI remapping finalize both legacy IDs and current
/// addresses to physical row addresses; spatial empty candidates stay nonexact.
/// Floating-point key and list-item predicates use the shared planner's
/// normalization before index planning, including comparisons involving signed
/// zeros and NaNs.
/// Keep `scope_fragments` as explicit caller context: it is not included in the
/// native result or its serialized evaluation-coverage column.
///
/// Within the pinned requested scope, `lower` contains guaranteed live matches
/// and `upper` contains every possible live match. Successful evaluation uses
/// the existing complete-predicate, contributor-coverage and overlay checks,
/// then finalizes both endpoints to live physical row addresses. Native
/// non-exact bounds are retained. Exactness alone is not a coverage proof.
///
/// In this initial profile, coverage is either the complete requested scope or
/// empty. If planning cannot prove safe evaluation (including uncovered
/// fragments, omitted overlapping contributors or stale overlays), no postings
/// are evaluated: the result is an empty lower bound, a compact full-fragment
/// upper bound over the requested scope, and empty evaluation coverage. Those
/// upper candidates require the full original predicate to be evaluated; they
/// are not final rows. Interpret full-fragment markers only within the pinned
/// snapshot's physical row bounds.
///
/// `index_name` is required and is the only eligible logical index. UUIDs in
/// `assigned_segments` must be unique compatible committed segments of that
/// name in the opened snapshot; an older segment build version is allowed.
/// All requested fragment IDs must exist. Validation precedes empty shortcuts
/// and execution-set construction, and does not mutate caller-owned inputs.
///
/// An empty scope returns an exact empty interval and empty coverage after
/// validation. A nonempty scope with no assigned segments or an ignored selected
/// name returns unknown bounds and empty coverage. Other indices never supply a
/// fallback. Unsupported predicate shapes also return unknown bounds.
///
/// # Errors
///
/// Empty/unknown names, duplicate/foreign/uncommitted UUIDs and unknown fragment
/// IDs are invalid input, even for an empty scope. Unsupported families/formats,
/// metadata corruption, I/O and unexpected execution failures remain errors.
///
/// This is a local snapshot-bound primitive. The caller owns global assignment
/// completeness, worker ownership, result merging and residual evaluation.
/// Existing exact-only retrieval APIs retain their original contract.
/// Only assigned segments contribute to search. This does not promise that
/// metadata discovery is limited to them: native validation may inspect other
/// segments' metadata. Legacy segments without embedded details can require
/// object-store existence probes.
///
/// # Example
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion_expr::{col, lit};
/// # use lance::{Dataset, Result};
/// use lance::dataset::retrieval::evaluate_assigned_scalar_filter;
/// use lance::index::DatasetIndexExt;
/// use lance_select::result::IndexExprResultWireFormat;
///
/// # async fn evaluate(dataset: Arc<Dataset>) -> Result<()> {
/// let segments = dataset.load_indices_by_name("value_idx").await?;
/// let assigned = segments.iter().map(|segment| segment.uuid).collect::<Vec<_>>();
/// let scope = dataset.fragment_bitmap().as_ref().clone();
/// let (bounds, coverage) = evaluate_assigned_scalar_filter(
///     &dataset, "value_idx", &col("value").eq(lit(1i32)), &scope, &assigned, &[],
/// ).await?;
/// if bounds.is_exact() && coverage == scope {
///     let _batch = bounds.serialize(&coverage, IndexExprResultWireFormat::TwoMask)?;
///     // Retain the requested scope and snapshot context alongside this batch.
/// } else {
///     // Preserve both bounds and arrange full-predicate residual evaluation.
/// }
/// # Ok(())
/// # }
/// ```
pub async fn evaluate_assigned_scalar_filter(
    dataset: &Arc<Dataset>,
    index_name: &str,
    expr: &Expr,
    scope_fragments: &RoaringBitmap,
    assigned_segments: &[Uuid],
    ignored_scalar_index_names: &[String],
) -> Result<(IndexExprResult, RoaringBitmap)> {
    if index_name.is_empty() {
        return Err(Error::invalid_input("index_name must be nonempty"));
    }
    // Preserve duplicate detection before constructing the execution UUID set.
    let mut sorted = assigned_segments.to_vec();
    sorted.sort_unstable();
    if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(Error::invalid_input(format!(
            "assigned_segments contains duplicate UUID {}",
            pair[0]
        )));
    }

    let selected = assigned_segments.iter().copied().collect::<HashSet<_>>();
    // `load_indices()` filters out segments whose format version exceeds this
    // build's reader limit; inspect raw committed metadata so unsupported
    // future versions are rejected before empty-scope or assignment shortcuts.
    for index in crate::index::loading::load_all_indices_by_name(dataset, index_name).await? {
        if crate::index::segment::unsupported_index_version(&index).is_some() {
            return Err(Error::not_supported(format!(
                "Index '{index_name}' segment {} has unsupported format version {}",
                index.uuid, index.index_version
            )));
        }
    }
    let indices = dataset.load_indices().await?;
    let named = indices
        .iter()
        .filter(|index| index.name == index_name)
        .collect::<Vec<_>>();
    let first = named.first().ok_or_else(|| {
        Error::invalid_input(format!(
            "Index '{index_name}' is not committed in dataset version {}",
            dataset.version().version
        ))
    })?;
    let field_id = first.keyed_field().ok_or_else(|| {
        Error::not_supported(format!(
            "Index '{index_name}' must have exactly one keyed scalar field"
        ))
    })?;
    let field = dataset.schema().field_by_id(field_id).ok_or_else(|| {
        Error::internal(format!(
            "Index '{index_name}' references missing field ID {field_id}"
        ))
    })?;
    let column = dataset
        .schema()
        .field_ancestry_by_id(field_id)
        .map(|ancestors| {
            lance_core::datatypes::format_field_path(
                &ancestors
                    .iter()
                    .map(|field| field.name.as_str())
                    .collect::<Vec<_>>(),
            )
        })
        .unwrap_or_else(|| field.name.clone());
    let mut assigned_address_domain = None;
    let mut index_family: Option<String> = None;
    let mut allow_conservative = false;
    let committed = named.iter().map(|index| index.uuid).collect::<HashSet<_>>();
    for index in &named {
        if index.keyed_field() != Some(field_id) {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} has incompatible keyed fields",
                index.uuid
            )));
        }
        let details = IndexDetails(fetch_index_details(dataset, &column, index).await?);
        if details.is_vector() {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' is not a scalar index"
            )));
        }
        let plugin = details.get_plugin()?;
        if ![
            BuiltinIndexType::BTree,
            BuiltinIndexType::Bitmap,
            BuiltinIndexType::LabelList,
            BuiltinIndexType::ZoneMap,
            BuiltinIndexType::BloomFilter,
            BuiltinIndexType::NGram,
            BuiltinIndexType::Fm,
            BuiltinIndexType::RTree,
        ]
        .iter()
        .any(|family| plugin.name().eq_ignore_ascii_case(family.as_str()))
        {
            return Err(Error::not_supported(format!(
                "Index '{index_name}' uses {}; assigned scalar evaluation currently supports only B-tree, Bitmap, LabelList, ZoneMap, BloomFilter, NGram, Fm, and RTree",
                plugin.name()
            )));
        }
        let plugin_name = plugin.name();
        if let Some(expected_family) = &index_family {
            if !plugin_name.eq_ignore_ascii_case(expected_family) {
                return Err(Error::invalid_input(format!(
                    "Index '{index_name}' segment {} uses incompatible index type {plugin_name} (expected {expected_family})",
                    index.uuid
                )));
            }
        } else {
            index_family = Some(plugin_name.to_string());
        }
        if plugin_name.eq_ignore_ascii_case(BuiltinIndexType::ZoneMap.as_str())
            || plugin_name.eq_ignore_ascii_case(BuiltinIndexType::BloomFilter.as_str())
            || plugin_name.eq_ignore_ascii_case(BuiltinIndexType::NGram.as_str())
            || plugin_name.eq_ignore_ascii_case(BuiltinIndexType::Fm.as_str())
            || plugin_name.eq_ignore_ascii_case(BuiltinIndexType::RTree.as_str())
        {
            allow_conservative = true;
        }
        let min_version = if plugin_name.eq_ignore_ascii_case(BuiltinIndexType::LabelList.as_str())
        {
            lance_index::scalar::label_list::LABEL_LIST_NULLS_MIN_VERSION
        } else {
            0
        };
        if index.index_version < min_version || index.index_version as u32 > plugin.version() {
            return Err(Error::not_supported(format!(
                "Index '{index_name}' segment {} has unsupported format version {}",
                index.uuid, index.index_version
            )));
        }
        if selected.contains(&index.uuid) {
            let address_domain =
                index_details_are_row_addrs(details.0.as_ref(), index.index_version);
            if assigned_address_domain.is_some_and(|previous| previous != address_domain) {
                return Err(Error::invalid_input(format!(
                    "assigned_segments for index '{index_name}' mixes row-ID and row-address segments"
                )));
            }
            assigned_address_domain = Some(address_domain);
        }
    }
    for uuid in assigned_segments {
        if !committed.contains(uuid) {
            return Err(Error::invalid_input(format!(
                "assigned_segments UUID {uuid} is not committed under index '{index_name}' in dataset version {}",
                dataset.version().version
            )));
        }
    }
    let unknown_fragments = scope_fragments - dataset.load_fragment_bitmap().await?.as_ref();
    if let Some(fragment) = unknown_fragments.min() {
        return Err(Error::invalid_input(format!(
            "scope_fragments contains unknown fragment ID {fragment}"
        )));
    }

    if scope_fragments.is_empty() {
        return Ok((
            IndexExprResult::exact(RowAddrMask::allow_nothing()),
            RoaringBitmap::new(),
        ));
    }
    let unknown_result = || {
        let mut upper = RowAddrTreeMap::new();
        for fragment in scope_fragments.iter() {
            upper.insert_fragment(fragment);
        }
        (
            IndexExprResult::at_most(RowAddrMask::from_allowed(upper)),
            RoaringBitmap::new(),
        )
    };
    if assigned_segments.is_empty()
        || ignored_scalar_index_names
            .iter()
            .any(|name| name == index_name)
    {
        return Ok(unknown_result());
    }

    let mut ignored = ignored_scalar_index_names
        .iter()
        .cloned()
        .collect::<HashSet<_>>();
    ignored.extend(
        indices
            .iter()
            .filter(|index| index.name != index_name)
            .map(|index| index.name.clone()),
    );
    let ignored = ignored.into_iter().collect::<Vec<_>>();
    let Ok((index_expr, scope, has_refine_expr)) = plan_assigned_scalar_filter(
        dataset,
        expr,
        Some(scope_fragments),
        &ignored,
        Some(&selected),
        allow_conservative,
    )
    .await?
    else {
        return Ok(unknown_result());
    };
    // The existing planner proves contributor coverage and overlay freshness.
    // Do not equate native bound exactness with those proofs.
    let loader = ScopedScalarIndexLoader::for_expr(
        &index_expr,
        dataset,
        Some(scope_fragments),
        Some(&selected),
    )
    .await?;
    let result = index_expr
        .evaluate_nullable(&loader, &NoOpMetricsCollector)
        .await?;
    let result = finalize_to_row_addrs(dataset, result.drop_nulls()).await?;
    let result = result
        .try_map(|mask| {
            let scope = scope.clone();
            async move {
                let mask = restrict_scalar_mask(dataset, scope, mask).await?;
                Ok::<_, Error>(Arc::unwrap_or_clone(mask))
            }
        })
        .await?;
    // If unindexed conjuncts remain in `refine_expr`, even an exact indexed
    // leaf (such as ZoneMap IS NULL) is only an upper bound on the full filter.
    let result = if has_refine_expr {
        IndexExprResult::at_most(result.upper).with_domain(MaskDomain::RowAddress)
    } else {
        result
    };
    Ok((result, scope))
}

// Reuse the exact helper's physical-scope and deletion finalization for each
// endpoint. IndexExprResult::try_map runs this only once for an exact interval.
async fn restrict_scalar_mask(
    dataset: &Arc<Dataset>,
    scope: RoaringBitmap,
    mask: RowAddrMask,
) -> Result<Arc<RowAddrMask>> {
    let filter = Box::pin(async move { Ok(Arc::new(mask)) });
    let prefilter =
        DatasetPreFilter::new_restricted_to_fragments(dataset.clone(), scope, Some(filter), true);
    prefilter.wait_for_ready().await?;
    Ok(prefilter.mask())
}

async fn plan_exact_scalar_filter(
    dataset: &Arc<Dataset>,
    expr: &Expr,
    scope_fragments: Option<&RoaringBitmap>,
    ignored_scalar_index_names: &[String],
    segment_uuids: Option<&HashSet<Uuid>>,
) -> Result<std::result::Result<(ScalarIndexExpr, RoaringBitmap), &'static str>> {
    Ok(plan_assigned_scalar_filter(
        dataset,
        expr,
        scope_fragments,
        ignored_scalar_index_names,
        segment_uuids,
        false,
    )
    .await?
    .map(|(index_expr, scope, _)| (index_expr, scope)))
}

async fn plan_assigned_scalar_filter(
    dataset: &Arc<Dataset>,
    expr: &Expr,
    scope_fragments: Option<&RoaringBitmap>,
    ignored_scalar_index_names: &[String],
    segment_uuids: Option<&HashSet<Uuid>>,
    allow_conservative: bool,
) -> Result<std::result::Result<(ScalarIndexExpr, RoaringBitmap, bool), &'static str>> {
    let mut ignored: HashSet<String> = ignored_scalar_index_names.iter().cloned().collect();
    if let Some(selected) = segment_uuids {
        // An omitted contributor can share a destination fragment after
        // compaction. Only use scalar index names whose complete scoped
        // contribution belongs to `selected`.
        for index in dataset.load_indices().await?.iter() {
            if !selected.contains(&index.uuid)
                && scope_fragments
                    .zip(index.fragment_bitmap.as_ref())
                    .is_none_or(|(scope, covered)| !scope.is_disjoint(covered))
            {
                ignored.insert(index.name.clone());
            }
        }
    }

    // Include system columns such as `_rowid` so preflight and residual
    // fallback agree instead of failing type resolution before planning.
    let schema = dataset.filterable_schema(&[])?;
    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let has_float = expr.exists(|node| {
        let data_type = node.get_type(&df_schema)?;
        let mut value_type = &data_type;
        loop {
            match value_type {
                DataType::Dictionary(_, values) => value_type = values.as_ref(),
                DataType::List(item) | DataType::LargeList(item) => value_type = item.data_type(),
                _ => break,
            }
        }
        Ok(value_type.is_floating())
    })?;
    // Float postings use total-order encodings; the planner restores value
    // semantics for signed zeros and NaNs. Leave other prepared expressions
    // intact, including native exact-empty ranges.
    let expr = if has_float {
        Cow::Owned(Planner::new(schema).optimize_expr(expr.clone())?)
    } else {
        Cow::Borrowed(expr)
    };

    let info = dataset
        .scalar_index_info_for_filter(expr.as_ref(), None, None, &ignored, true)
        .await?;
    let plan = create_filter_plan(expr.into_owned(), &info, true)?;
    if !allow_conservative && !plan.is_exact_index_search() {
        return Ok(Err("predicate needs a residual recheck"));
    }
    let Some(index_expr) = plan.index_query else {
        return Ok(Err("predicate has no scalar index search"));
    };
    let has_refine_expr = plan.refine_expr.is_some();

    let live = dataset.load_fragment_bitmap().await?;
    let scope =
        scope_fragments.map_or_else(|| live.as_ref().clone(), |scope| scope & live.as_ref());
    let fragments: Vec<Fragment> = dataset
        .load_all_fragments()
        .await?
        .iter()
        .filter(|fragment| scope.contains(fragment.id as u32))
        .cloned()
        .collect();
    if fragments
        .iter()
        .any(|fragment| fragment.physical_rows.is_none())
    {
        return Ok(Err("fragment lacks a physical row count"));
    }

    let covered = ScalarIndexExec::fragments_covered_by_index_query(&index_expr, dataset).await?;
    if !scope.is_subset(&covered) {
        return Ok(Err(
            "scalar index coverage does not include all requested fragments",
        ));
    }

    if has_overlay_stale_scalar_rows(dataset, &index_expr, &fragments, segment_uuids).await? {
        return Ok(Err("scalar index contains overlay-stale rows"));
    }

    Ok(Ok((index_expr, scope, has_refine_expr)))
}

async fn has_overlay_stale_scalar_rows(
    dataset: &Arc<Dataset>,
    index_expr: &ScalarIndexExpr,
    fragments: &[Fragment],
    segment_uuids: Option<&HashSet<Uuid>>,
) -> Result<bool> {
    if !dataset.manifest.uses_stable_row_ids()
        && fragments
            .iter()
            .all(|fragment| fragment.overlays.is_empty())
    {
        return Ok(false);
    }
    let mut searches = Vec::new();
    let mut stack = vec![index_expr];
    while let Some(node) = stack.pop() {
        match node {
            ScalarIndexExpr::Not(inner) => stack.push(inner),
            ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                stack.push(lhs);
                stack.push(rhs);
            }
            ScalarIndexExpr::Query(search) => {
                searches.push((search.column.as_str(), search.index_name.as_str()));
            }
        }
    }
    let visibility =
        IndexVisibility::for_scalar_indices(dataset.clone(), &searches, fragments, segment_uuids)
            .await?;
    Ok(!visibility.is_empty())
}
