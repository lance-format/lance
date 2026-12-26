// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::UInt64Type;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use datafusion::execution::TaskContext;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use lance_arrow::iter_str_array;
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tokio::spawn_cpu;
use lance_datafusion::exec::execute_plan_with_context;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::InvertedIndex;
use lance_index::scalar::inverted::document_tokenizer::{DocType, LanceTokenizer};
use lance_index::scalar::inverted::query::{
    FtsQuery, MatchQuery, Operator, try_collect_query_tokens,
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::{MetadataExecutionError, Scanner, TotalHits, TrackTotalHits};
use crate::dataset::Dataset;
use crate::dataset::index::IndexReadSchedulers;
use crate::index::frag_reuse::resolve_query_segment_coverages;
use crate::index::loading::load_all_indices;
use crate::index::scalar::inverted::{
    load_fts_tokenizer_params, load_segment_details, load_segment_params, resolve_fts_field,
};
use crate::index::scalar::open_scalar_index_for_pruning;
use crate::io::exec::fts::default_text_tokenizer;
use crate::{Error, Result};

fn unsupported(reason: &str) -> MetadataExecutionError {
    MetadataExecutionError::UnsupportedMetadata(reason.into())
}

fn positive_leaves(
    query: &FtsQuery,
) -> std::result::Result<Vec<&MatchQuery>, MetadataExecutionError> {
    match query {
        // The counter looks up the analyzed terms as they are, so a leaf that
        // expands its vocabulary would be undercounted.
        FtsQuery::Match(m) if m.operator == Operator::Or && !m.expands_vocabulary() => Ok(vec![m]),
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
        if self.minimum_should_match.is_some() {
            return Err(unsupported(
                "total_hits does not support minimum_should_match",
            ));
        }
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
        let segments = self
            .fts_segments(column, DocumentGranularity::Row)
            .await?
            .unwrap_or_default();
        let mut tokenizer = if segments.is_empty() {
            match load_fts_tokenizer_params(
                &self.dataset,
                column,
                DocumentGranularity::Row,
                self.fts_index_name(),
            )
            .await?
            {
                Some(params) => params.build()?,
                None => default_text_tokenizer(),
            }
        } else {
            // The details check that the segments agree, but they do not record
            // custom stop words, so the analyzer comes from the segment itself.
            load_segment_details(&self.dataset, column, &segments).await?;
            load_segment_params(&self.dataset, &segments[0])
                .await?
                .build()?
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

        let terms = Arc::new(terms);
        let mut scope = self.clone();
        scope.full_text_query = None;
        scope.fts_index_selection = None;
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
        terms: &Arc<BTreeSet<String>>,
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
        // Modern inverted segments store physical addresses even on tables
        // with stable row IDs. Only use address masks when every segment is
        // in that domain. Older logical-ID segments still need the flat path.
        let stable = self.dataset.manifest.uses_stable_row_ids();
        if !segments.is_empty()
            && segments.iter().all(|segment| {
                segment.fragment_bitmap.is_some() && (!stable || segment.results_are_row_addrs())
            })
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
            let work: Vec<(&IndexMetadata, RoaringBitmap)> = segments
                .iter()
                .zip(coverages)
                .filter_map(|(segment, covered)| {
                    let owned = &covered & &eligible;
                    (!owned.is_empty()).then_some((segment, owned))
                })
                .collect();
            let mut count = 0u64;
            if !work.is_empty() {
                let work_segments: Vec<&IndexMetadata> =
                    work.iter().map(|(segment, _)| *segment).collect();
                let cap_concurrency = self.fts_count_concurrency(&work_segments).await;
                let primary_io = self.dataset.table_state.storage.io_parallelism().max(1);
                let stored = load_all_indices(&self.dataset).await?;
                let stored_ref = stored.as_slice();
                let schedulers = IndexReadSchedulers::default();
                let schedulers_ref = &schedulers;
                let wave_size = match mode {
                    TrackTotalHits::UpTo(_) => cap_concurrency,
                    _ => cap_concurrency.saturating_mul(4).max(cap_concurrency),
                };

                for wave in work.chunks(wave_size) {
                    // Stage 1: bounded concurrent segment opens sharing one ScanScheduler per store.
                    let mut opened = Vec::with_capacity(wave.len());
                    let mut deferred_open_err = None;
                    let mut open_stream = stream::iter(0..wave.len())
                        .map(|idx| async move {
                            let (segment, _) = &wave[idx];
                            let index = self
                                .open_fts_segment_shared(
                                    column,
                                    segment,
                                    stored_ref,
                                    schedulers_ref,
                                )
                                .await?;
                            Ok::<_, Error>((index, idx))
                        })
                        .buffered(cap_concurrency);
                    while let Some(item) = open_stream.next().await {
                        match item {
                            Ok(entry) => opened.push(entry),
                            Err(err) => {
                                deferred_open_err = Some(err);
                                break;
                            }
                        }
                    }
                    drop(open_stream);

                    // Stage 2: in-memory filter and early certification in segment order.
                    let mut surviving = Vec::with_capacity(opened.len());
                    for (index, idx) in opened {
                        let owned = &wave[idx].1;
                        if index.is_legacy() || !index.deleted_fragments().is_disjoint(owned) {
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
                        surviving.push((index, idx));
                    }

                    if !surviving.is_empty() {
                        // Stage 3: build masks in a phase disjoint from ScanScheduler reads.
                        let masks = if self.filter.is_none() {
                            let owned_refs: Vec<&RoaringBitmap> =
                                surviving.iter().map(|(_, idx)| &wave[*idx].1).collect();
                            build_wave_unfiltered_masks(&self.dataset, &owned_refs, primary_io)
                                .await?
                        } else {
                            let mut masks = Vec::with_capacity(surviving.len());
                            for (_, idx) in &surviving {
                                let owned = &wave[*idx].1;
                                let mut predicate = self.clone();
                                predicate.with_fragments(
                                    targets
                                        .iter()
                                        .filter(|f| owned.contains(f.id as u32))
                                        .cloned()
                                        .collect(),
                                );
                                predicate.empty_project()?.with_row_address();
                                let plan = predicate.create_plan().await?;
                                let mut stream = execute_plan_with_context(
                                    plan,
                                    predicate.execution_options(),
                                    context.clone(),
                                )?;
                                let mut allowed = RowAddrTreeMap::new();
                                while let Some(batch) = stream.try_next().await? {
                                    let rows = batch.column_by_name(ROW_ADDR).ok_or_else(|| {
                                        Error::internal("missing lexical prefilter row addresses")
                                    })?;
                                    allowed.extend(
                                        rows.as_primitive::<UInt64Type>().values().iter().copied(),
                                    );
                                }
                                masks.push(Arc::new(RowAddrMask::from_allowed(allowed)));
                            }
                            masks
                        };

                        // Stage 4: bounded concurrent term counting using the shared schedulers.
                        let remaining = cap - count;
                        let mut count_stream = stream::iter(surviving.into_iter().zip(masks))
                            .map(|((index, idx), mask)| async move {
                                let segment_count = index
                                    .try_count_term_rows(terms, mask.as_ref(), remaining)
                                    .await?;
                                Ok::<_, Error>((idx, segment_count))
                            })
                            .buffered(cap_concurrency);
                        while let Some(item) = count_stream.next().await {
                            let (idx, Some(segment_count)) = item? else {
                                continue;
                            };
                            count = count.saturating_add(segment_count).min(cap);
                            if count == cap {
                                return Ok(cap);
                            }
                            residual -= &wave[idx].1;
                        }
                    }

                    if let Some(err) = deferred_open_err {
                        return Err(err);
                    }
                }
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

    async fn fts_count_concurrency(&self, segments: &[&IndexMetadata]) -> usize {
        if segments.len() <= 1 {
            return 1;
        }
        let mut cap = self.dataset.table_state.storage.io_parallelism().max(1);
        let mut seen_base_ids = HashSet::new();
        for segment in segments {
            if !seen_base_ids.insert(segment.base_id) {
                continue;
            }
            let Ok(store) = self.dataset.storage_for_index(segment).await else {
                // Defer the base-store resolution error until Stage 1 reaches this segment.
                return 1;
            };
            cap = cap.min(store.io_parallelism().max(1));
        }
        cap.min(segments.len()).max(1)
    }

    async fn open_fts_segment_shared(
        &self,
        column: &str,
        segment: &IndexMetadata,
        stored: &[IndexMetadata],
        schedulers: &IndexReadSchedulers,
    ) -> Result<Arc<InvertedIndex>> {
        let index = open_scalar_index_for_pruning(
            &self.dataset,
            column,
            segment,
            stored,
            None,
            Some(schedulers),
        )
        .await?;
        lance_index::scalar::downcast_scalar_index::<InvertedIndex>(index).map_err(|_| {
            Error::invalid_input(format!(
                "Index for column {} and segment {} is not an inverted index",
                column, segment.uuid
            ))
        })
    }

    async fn count_flat_terms(
        &self,
        column: &str,
        terms: &Arc<BTreeSet<String>>,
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
        let stream = execute_plan_with_context(plan, scope.execution_options(), context)?;
        let field = resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;
        let mut stream = self
            .dataset
            .fts_documents(field.final_field_id, stream, column)?;
        // A fully prefetched stream can remain ready across many batches. Give
        // other queries and cancellation a turn between documents in that case.
        let mut text_bytes = 0usize;
        let mut count = 0;
        while let Some(batch) = stream.try_next().await? {
            let texts = batch
                .column_by_name(column)
                .ok_or_else(|| Error::internal("missing lexical residual text"))?;
            for (row, text) in iter_str_array(texts.as_ref()).enumerate() {
                let Some(text) = text else { continue };
                if text_bytes >= TEXT_WORK_BYTES {
                    tokio::task::yield_now().await;
                    text_bytes = 0;
                }
                text_bytes = text_bytes.saturating_add(text.len().max(1));
                let matched = if text.len() >= TEXT_WORK_BYTES {
                    large_document_matches(
                        texts.slice(row, 1),
                        terms.clone(),
                        tokenizer.box_clone(),
                    )
                    .await?
                } else {
                    matches_terms(tokenizer.as_mut(), text, terms, || false)?
                };
                count += u64::from(matched);
                if count == budget {
                    return Ok(count);
                }
            }
        }
        Ok(count)
    }
}

const TEXT_WORK_BYTES: usize = 64 * 1024;

async fn build_wave_unfiltered_masks(
    dataset: &Dataset,
    wave_owned: &[&RoaringBitmap],
    primary_io_parallelism: usize,
) -> Result<Vec<Arc<RowAddrMask>>> {
    let trust_physical_rows = dataset.manifest.writer_version.is_some();
    let mut needs_io = BTreeSet::new();
    for owned in wave_owned {
        for frag_id in owned.iter() {
            let Some(fragment) = dataset.find_fragment(u64::from(frag_id)) else {
                continue;
            };
            if fragment.deletion_file.is_some()
                || !trust_physical_rows
                || fragment.physical_rows.is_none()
            {
                needs_io.insert(frag_id);
            }
        }
    }
    let fragments_needing_io: Vec<_> = needs_io
        .into_iter()
        .filter_map(|frag_id| dataset.get_fragment(frag_id as usize))
        .collect();
    let fetched: HashMap<u32, RoaringBitmap> = if fragments_needing_io.is_empty() {
        HashMap::new()
    } else {
        stream::iter(fragments_needing_io)
            .map(|fragment| async move {
                let frag_id = fragment.id() as u32;
                let num_rows = fragment.physical_rows().await?;
                let mut live_rows = RoaringBitmap::new();
                live_rows.insert_range(0..num_rows as u32);
                if let Some(deletions) = fragment.get_deletion_vector().await? {
                    live_rows -= &RoaringBitmap::from(deletions.as_ref());
                }
                Ok::<_, Error>((frag_id, live_rows))
            })
            .buffered(primary_io_parallelism)
            .try_collect()
            .await?
    };

    let mut masks = Vec::with_capacity(wave_owned.len());
    for owned in wave_owned {
        let mut allowed = RowAddrTreeMap::new();
        for frag_id in owned.iter() {
            let Some(fragment) = dataset.find_fragment(u64::from(frag_id)) else {
                continue;
            };
            if let Some(live_rows) = fetched.get(&frag_id) {
                allowed.insert_bitmap(frag_id, live_rows.clone());
            } else if let Some(num_rows) = trust_physical_rows
                .then_some(fragment.physical_rows)
                .flatten()
            {
                let mut live_rows = RoaringBitmap::new();
                live_rows.insert_range(0..num_rows as u32);
                allowed.insert_bitmap(frag_id, live_rows);
            }
        }
        masks.push(Arc::new(RowAddrMask::from_allowed(allowed)));
    }
    Ok(masks)
}

fn matches_terms(
    tokenizer: &mut dyn LanceTokenizer,
    text: &str,
    terms: &BTreeSet<String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<bool> {
    let mut tokens = tokenizer.token_stream_for_doc(text);
    let mut examined = 0usize;
    while let Some(token) = tokens.try_next().map_err(Error::invalid_input)? {
        if terms.contains(&token.text) {
            return Ok(true);
        }
        examined += 1;
        if examined.is_multiple_of(256) && cancelled() {
            break;
        }
    }
    Ok(false)
}

async fn large_document_matches(
    text: arrow_array::ArrayRef,
    terms: Arc<BTreeSet<String>>,
    tokenizer: Box<dyn LanceTokenizer>,
) -> Result<bool> {
    // The queued job has no strong references to the input. A running job sees
    // the last query-side owner disappear when the awaiting stream is dropped.
    let document = Arc::new((text, terms, tokenizer));
    let pending = Arc::downgrade(&document);
    let result = spawn_cpu(move || {
        let Some(document) = pending.upgrade() else {
            return Ok(false);
        };
        let (text, terms, tokenizer) = document.as_ref();
        let text = iter_str_array(text.as_ref())
            .next()
            .flatten()
            .expect("one non-null document");
        matches_terms(tokenizer.box_clone().as_mut(), text, terms, || {
            Arc::strong_count(&document) == 1
        })
    })
    .await;
    drop(document);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, StringArray};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::exec::{get_session_context, get_task_context};
    use lance_tokenizer::BoxTokenStream;
    use std::sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Debug, Clone)]
    struct AbortOnFirstDocument {
        tokenizer: Box<dyn LanceTokenizer>,
        abort: Arc<OnceLock<tokio::task::AbortHandle>>,
        documents: Arc<AtomicUsize>,
    }

    impl LanceTokenizer for AbortOnFirstDocument {
        fn token_stream_for_doc<'a>(&'a mut self, text: &'a str) -> BoxTokenStream<'a> {
            if self.documents.fetch_add(1, Ordering::Relaxed) == 0 {
                self.abort.get().unwrap().abort();
            }
            self.tokenizer.token_stream_for_doc(text)
        }
        fn token_stream_for_search<'a>(&'a mut self, query: &'a str) -> BoxTokenStream<'a> {
            self.tokenizer.token_stream_for_search(query)
        }
        fn box_clone(&self) -> Box<dyn LanceTokenizer> {
            Box::new(self.clone())
        }
        fn doc_type(&self) -> DocType {
            DocType::Text
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn flat_count_cancellation_interrupts_a_ready_text_batch() {
        let dir = TempStrDir::default();
        let docs = 256;
        let array = StringArray::from_iter_values(std::iter::repeat_n("filler ".repeat(256), docs));
        let batch = RecordBatch::try_from_iter([("text", Arc::new(array) as ArrayRef)]).unwrap();
        let ds = crate::Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &dir,
            None,
        )
        .await
        .unwrap();
        let mut scanner = ds.scan();
        scanner.batch_size(docs);
        let opts = scanner.execution_options();
        let context = get_task_context(&get_session_context(&opts), &opts).unwrap();
        let fragments = ds.fragments().iter().map(|f| f.id as u32).collect();
        let documents = Arc::new(AtomicUsize::new(0));
        let abort = Arc::new(OnceLock::new());
        let mut tokenizer: Box<dyn LanceTokenizer> = Box::new(AbortOnFirstDocument {
            tokenizer: default_text_tokenizer(),
            documents: documents.clone(),
            abort: abort.clone(),
        });
        let count = tokio::spawn(async move {
            scanner
                .count_flat_terms(
                    "text",
                    &Arc::new(BTreeSet::from(["absent".to_owned()])),
                    &mut tokenizer,
                    &fragments,
                    u64::MAX,
                    context,
                )
                .await
        });
        abort.set(count.abort_handle()).unwrap();
        assert!(count.await.unwrap_err().is_cancelled());
        assert!((1..docs).contains(&documents.load(Ordering::Relaxed)));
    }
    #[test]
    fn oversized_tokenization_stops_at_a_token_checkpoint() {
        let mut tokenizer = default_text_tokenizer();
        let mut checks = 0;
        let matches = matches_terms(
            tokenizer.as_mut(),
            &format!("{}needle", "filler ".repeat(4096)),
            &BTreeSet::from(["needle".to_owned()]),
            || {
                checks += 1;
                true
            },
        )
        .unwrap();
        assert_eq!(checks, 1);
        assert!(!matches);
    }
}
