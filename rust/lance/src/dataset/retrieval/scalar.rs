// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;

use datafusion_expr::Expr;
use lance_index::{
    metrics::NoOpMetricsCollector,
    prefilter::PreFilter,
    scalar::expression::{ScalarIndexExpr, ScalarIndexLoader, create_filter_plan},
};
use lance_select::{MaskDomain, RowAddrMask};
use lance_table::format::Fragment;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::index::DatasetIndexExt;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::visibility::IndexVisibility;
use crate::io::exec::scalar_index::{ScalarIndexExec, ScopedScalarIndexLoader};
use crate::{Dataset, Result};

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
/// with stable row IDs enabled.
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
/// without reading scalar index postings.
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
        ScopedScalarIndexLoader::for_expr(&index_expr, dataset, scope_fragments, segment_uuids);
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
    let filter = Box::pin(async move { Ok(Arc::new(result.drop_nulls().lower)) });
    let prefilter = DatasetPreFilter::new_restricted_to_fragments_in_domain(
        dataset.clone(),
        scope,
        Some(filter),
        true,
    );
    prefilter.wait_for_ready().await?;
    Ok(ExactScalarEval::Exact {
        mask: prefilter.mask(),
        domain: MaskDomain::RowAddress,
    })
}

async fn plan_exact_scalar_filter(
    dataset: &Arc<Dataset>,
    expr: &Expr,
    scope_fragments: Option<&RoaringBitmap>,
    ignored_scalar_index_names: &[String],
    segment_uuids: Option<&HashSet<Uuid>>,
) -> Result<std::result::Result<(ScalarIndexExpr, RoaringBitmap), &'static str>> {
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

    let info = dataset
        .scalar_index_info_for_filter(expr, None, &ignored, true)
        .await?;
    let plan = create_filter_plan(expr.clone(), &info, true)?;
    if !plan.is_exact_index_search() {
        return Ok(Err("predicate needs a residual recheck"));
    }
    let Some(index_expr) = plan.index_query else {
        return Ok(Err("predicate has no scalar index search"));
    };

    let scope = scope_fragments.map_or_else(
        || dataset.table_state.fragment_bitmap.as_ref().clone(),
        |scope| scope & dataset.table_state.fragment_bitmap.as_ref(),
    );
    let fragments: Vec<Fragment> = dataset
        .fragments()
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

    Ok(Ok((index_expr, scope)))
}

async fn has_overlay_stale_scalar_rows(
    dataset: &Arc<Dataset>,
    index_expr: &ScalarIndexExpr,
    fragments: &[Fragment],
    segment_uuids: Option<&HashSet<Uuid>>,
) -> Result<bool> {
    if fragments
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
