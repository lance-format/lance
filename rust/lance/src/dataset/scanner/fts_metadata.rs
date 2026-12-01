// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow::datatypes::UInt64Type;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use datafusion::execution::TaskContext;
use futures::{FutureExt, TryStreamExt, future::BoxFuture};
use lance_arrow::iter_str_array;
use lance_core::ROW_ID;
use lance_core::utils::address::RowAddress;
use lance_datafusion::exec::execute_plan_with_context;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::document_tokenizer::{DocType, LanceTokenizer};
use lance_index::scalar::inverted::query::{
    FtsQuery, MatchQuery, Operator, try_collect_query_tokens,
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::{MetadataExecutionError, Scanner, TotalHits, TrackTotalHits};
use crate::index::frag_reuse::resolve_query_segment_coverages;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::scalar::inverted::{load_segment_details, load_segments};
use crate::io::exec::fts::{default_text_tokenizer, segments::open_fts_segments_without_coverage};
use crate::{Error, Result};
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;

fn unsupported(reason: &str) -> MetadataExecutionError {
    MetadataExecutionError::UnsupportedMetadata(reason.into())
}

fn positive_leaves(
    query: &FtsQuery,
) -> std::result::Result<Vec<&MatchQuery>, MetadataExecutionError> {
    match query {
        FtsQuery::Match(m) if m.operator == Operator::Or && m.fuzziness == Some(0) => Ok(vec![m]),
        FtsQuery::Boolean(b)
            if b.must.is_empty() && b.must_not.is_empty() && !b.should.is_empty() =>
        {
            let mut leaves = Vec::new();
            for child in &b.should {
                leaves.extend(positive_leaves(child)?);
            }
            Ok(leaves)
        }
        _ => Err(unsupported(
            "total_hits supports exact term and positive OR text queries",
        )),
    }
}

impl Scanner {
    pub(super) async fn fts_hit_counter(
        &self,
        mode: TrackTotalHits,
        context: Arc<TaskContext>,
    ) -> std::result::Result<BoxFuture<'static, Result<TotalHits>>, MetadataExecutionError> {
        if (!self.prefilter && !self.filter.is_none())
            || self.external_row_mask.is_some()
            || self.physical_row_addr_prefilter.is_some()
            || self.scalar_index_selection.is_some()
        {
            return Err(unsupported(
                "total_hits requires an embedded row-level FTS scan with an optional scalar prefilter",
            ));
        }
        let input = self
            .full_text_query
            .as_ref()
            .expect("FTS count requires an FTS query");
        positive_leaves(&input.query)?;
        let resolved = self.resolve_full_text_search_query(input).await?;
        let leaves = positive_leaves(&resolved.query)?;
        let column = leaves[0]
            .column
            .as_deref()
            .ok_or_else(|| unsupported("missing FTS column"))?;
        if leaves.iter().any(|leaf| {
            leaf.column.as_deref() != Some(column)
                || leaf.document_granularity != Some(DocumentGranularity::Row)
        }) || !self.dataset.schema().fields.iter().any(|field| {
            field.name == column
                && matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8)
        }) {
            return Err(unsupported(
                "total_hits requires one scalar text column at row granularity",
            ));
        }
        let segments = load_segments(&self.dataset, column, DocumentGranularity::Row)
            .await?
            .unwrap_or_default();
        let mut tokenizer = if segments.is_empty() {
            default_text_tokenizer()
        } else {
            let details = load_segment_details(&self.dataset, column, &segments).await?;
            InvertedIndexParams::try_from(&details)?.build()?
        };
        if !matches!(tokenizer.doc_type(), DocType::Text) {
            return Err(unsupported(
                "total_hits requires a single text document per row",
            ));
        }
        let mut terms = BTreeSet::new();
        for leaf in leaves {
            terms.extend(try_collect_query_tokens(&leaf.terms, &mut tokenizer)?);
        }

        let mut scope = self.clone();
        scope.full_text_query = None;
        scope.ordering = None;
        scope.limit = None;
        scope.offset = None;
        scope.legacy_with_row_id = false;
        scope.legacy_with_row_addr = false;
        scope.fragment_id_column = None;
        scope.scan_stats_callback = None;
        scope.strict_batch_size = false;
        let column = column.to_owned();
        Ok(async move {
            let total = scope
                .count_lexical_rows(&column, &terms, tokenizer, &segments, mode, context)
                .await?;
            Ok(mode.summarize(total))
        }
        .boxed())
    }

    async fn count_lexical_rows(
        &self,
        column: &str,
        terms: &BTreeSet<String>,
        mut tokenizer: Box<dyn LanceTokenizer>,
        segments: &[IndexMetadata],
        mode: TrackTotalHits,
        context: Arc<TaskContext>,
    ) -> Result<u64> {
        if terms.is_empty() {
            return Ok(0);
        }
        let cap = match mode {
            TrackTotalHits::UpTo(cap) => cap.get(),
            _ => u64::MAX,
        };
        let targets = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        let mut residual: RoaringBitmap = targets.iter().map(|f| f.id as u32).collect();
        // Ambiguous, overlay-affected and legacy fragments are verified against
        // visible values, so there is no cross-segment set of visited row IDs.
        if !self.dataset.manifest.uses_stable_row_ids()
            && !segments.is_empty()
            && segments
                .iter()
                .all(|segment| segment.fragment_bitmap.is_some())
        {
            let refs = segments.iter().collect::<Vec<_>>();
            let coverages = resolve_query_segment_coverages(&self.dataset, &refs).await?;
            let mut eligible: RoaringBitmap = targets
                .iter()
                .filter(|f| f.overlays.is_empty())
                .map(|f| f.id as u32)
                .collect();
            let mut seen = RoaringBitmap::new();
            for covered in &coverages {
                eligible -= &(&seen & covered);
                seen |= covered;
            }
            let mut count = 0u64;
            for (segment, covered) in segments.iter().zip(coverages) {
                let owned = &covered & &eligible;
                if owned.is_empty() {
                    continue;
                }
                let indices = open_fts_segments_without_coverage(
                    &self.dataset,
                    column,
                    std::slice::from_ref(segment),
                    &NoOpMetricsCollector,
                )
                .await?;
                let index = &indices[0];
                if index.is_legacy() || !index.deleted_fragments().is_disjoint(&owned) {
                    continue;
                }

                if matches!(mode, TrackTotalHits::UpTo(_))
                    && self.filter.is_none()
                    && index.certifies_term_rows(terms, cap - count, |lo, hi| {
                        let lo = RowAddress::new_from_u64(lo);
                        let hi = RowAddress::new_from_u64(hi);
                        let id = lo.fragment_id();
                        if id != hi.fragment_id() || !owned.contains(id) {
                            return None;
                        }
                        let fragment = self.dataset.find_fragment(u64::from(id))?;
                        if hi.row_offset() as usize >= fragment.physical_rows? {
                            return None;
                        }
                        match &fragment.deletion_file {
                            None => Some(0),
                            Some(file) => file.num_deleted_rows.map(|n| n as u64),
                        }
                    })
                {
                    return Ok(cap);
                }
                let mask = if self.filter.is_none() {
                    match DatasetPreFilter::create_restricted_deletion_mask(
                        self.dataset.clone(),
                        owned.clone(),
                    ) {
                        Some(mask) => mask.await?,
                        None => Arc::new(RowAddrMask::default()),
                    }
                } else {
                    let mut predicate = self.clone();
                    predicate.with_fragments(
                        targets
                            .iter()
                            .filter(|f| owned.contains(f.id as u32))
                            .cloned()
                            .collect(),
                    );
                    predicate.empty_project()?.with_row_id();
                    let plan = predicate.create_plan().await?;
                    let mut stream = execute_plan_with_context(
                        plan,
                        predicate.execution_options(),
                        context.clone(),
                    )?;
                    let mut allowed = RowAddrTreeMap::new();
                    while let Some(batch) = stream.try_next().await? {
                        let rows = batch
                            .column_by_name(ROW_ID)
                            .ok_or_else(|| Error::internal("missing lexical prefilter row IDs"))?;
                        allowed.extend(rows.as_primitive::<UInt64Type>().values().iter().copied());
                    }
                    Arc::new(RowAddrMask::from_allowed(allowed))
                };
                let Some(segment_count) = index
                    .try_count_term_rows(terms, mask.as_ref(), cap - count)
                    .await?
                else {
                    continue;
                };
                count += segment_count;
                if count == cap {
                    return Ok(count);
                }
                residual -= &owned;
            }
            if residual.is_empty() {
                return Ok(count);
            }
            return Ok(count
                + self
                    .count_flat_terms(
                        column,
                        terms,
                        &mut tokenizer,
                        &residual,
                        cap - count,
                        context,
                    )
                    .await?);
        }

        self.count_flat_terms(column, terms, &mut tokenizer, &residual, cap, context)
            .await
    }

    async fn count_flat_terms(
        &self,
        column: &str,
        terms: &BTreeSet<String>,
        tokenizer: &mut Box<dyn LanceTokenizer>,
        fragments: &RoaringBitmap,
        budget: u64,
        context: Arc<TaskContext>,
    ) -> Result<u64> {
        let mut scope = self.clone();
        let targets = self
            .fragments
            .as_deref()
            .unwrap_or_else(|| self.dataset.fragments());
        scope.with_fragments(
            targets
                .iter()
                .filter(|f| fragments.contains(f.id as u32))
                .cloned()
                .collect(),
        );
        scope.project(&[column])?;
        let plan = scope.create_plan().await?;
        let mut stream = execute_plan_with_context(plan, scope.execution_options(), context)?;
        // A fully prefetched stream can remain ready across many batches. Give
        // other queries and cancellation a turn between documents in that case.
        let mut text_bytes = 0usize;
        let mut count = 0;
        while let Some(batch) = stream.try_next().await? {
            let texts = batch
                .column_by_name(column)
                .ok_or_else(|| Error::internal("missing lexical residual text"))?;
            for text in iter_str_array(texts.as_ref()).flatten() {
                if text_bytes >= 64 * 1024 {
                    tokio::task::yield_now().await;
                    text_bytes = 0;
                }
                text_bytes = text_bytes.saturating_add(text.len().max(1));
                let mut tokens = tokenizer.token_stream_for_doc(text);
                while let Some(token) = tokens.try_next().map_err(Error::invalid_input)? {
                    if terms.contains(&token.text) {
                        count += 1;
                        break;
                    }
                }
                if count == budget {
                    return Ok(count);
                }
            }
        }
        Ok(count)
    }
}
