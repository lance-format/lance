// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory-accounted indexing, phrase search, and compound-query combiners for
//! [`FtsMemIndex`](super::FtsMemIndex).

use lance_index::scalar::inverted::FtsSearchResults;

use super::super::fts_memory::{
    ENGLISH_STEM_CACHE_ENTRY_BYTES, JsonDocAdmission, MAX_ENGLISH_STEM_CACHE_BYTES,
    hashset_table_bytes, pre_admit_json_doc_scratch,
};
use super::*;

impl TailIndex {
    /// Pre-admit the exact publication delta into `transient_res` under
    /// `writer_term_cache` BEFORE mutating any tail state, guaranteeing atomic
    /// rollback (zero partial snapshot published) on `ResourcesExhausted`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_batch_with_memory(
        &self,
        document_position_start: u64,
        documents: Vec<DocumentMetadata>,
        total_tokens: u64,
        term_builders: FxHashMap<Arc<str>, BatchTermBuilder>,
        with_position: bool,
        transient_res: Option<&MemoryReservation>,
    ) -> Result<()> {
        self.append_batch_inner(
            None,
            document_position_start,
            documents,
            total_tokens,
            term_builders,
            with_position,
            transient_res,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_batch_inner(
        &self,
        batch_position: Option<usize>,
        document_position_start: u64,
        documents: Vec<DocumentMetadata>,
        total_tokens: u64,
        term_builders: FxHashMap<Arc<str>, BatchTermBuilder>,
        with_position: bool,
        transient_res: Option<&MemoryReservation>,
    ) -> Result<()> {
        let mut cache = self
            .writer_term_cache
            .lock()
            .expect("writer term cache poisoned — single-writer invariant violated");
        // Mirrors `memory_size`'s per-term arithmetic; keep the two in step.
        let cache_before = term_cache_bytes(cache.capacity());

        if let Some(res) = transient_res {
            let mut pub_delta = 0usize;
            let mut new_terms = 0usize;
            for (term, builder) in &term_builders {
                let pos_offsets = if with_position {
                    checked_mul_bytes(
                        checked_add_bytes(builder.frequencies.len(), 1, "FTS positions offsets")?,
                        std::mem::size_of::<u32>(),
                        "FTS positions offsets",
                    )?
                } else {
                    0
                };
                let pos_data = if with_position {
                    checked_mul_bytes(
                        builder.pos_data.capacity(),
                        std::mem::size_of::<u32>(),
                        "FTS positions data",
                    )?
                } else {
                    0
                };
                let chunk_bytes = checked_add_bytes(
                    checked_add_bytes(
                        std::mem::size_of::<TermChunk>(),
                        checked_mul_bytes(
                            builder.row_positions.capacity(),
                            std::mem::size_of::<u64>(),
                            "FTS chunk row_positions",
                        )?,
                        "FTS chunk",
                    )?,
                    checked_add_bytes(
                        checked_mul_bytes(
                            builder.frequencies.capacity(),
                            std::mem::size_of::<u32>(),
                            "FTS chunk frequencies",
                        )?,
                        checked_add_bytes(pos_offsets, pos_data, "FTS chunk positions")?,
                        "FTS chunk",
                    )?,
                    "FTS chunk",
                )?;
                let slice_bytes =
                    checked_add_bytes(std::mem::size_of::<TermSlice>(), chunk_bytes, "FTS slice")?;
                pub_delta = checked_add_bytes(pub_delta, slice_bytes, "FTS publication delta")?;
                if !cache.contains_key(term) {
                    new_terms += 1;
                    let term_overhead = checked_add_bytes(
                        std::mem::size_of::<Arc<str>>()
                            + SKIPMAP_ENTRY_OVERHEAD
                            + std::mem::size_of::<TermSlice>(),
                        term.len(),
                        "FTS new term",
                    )?;
                    pub_delta =
                        checked_add_bytes(pub_delta, term_overhead, "FTS publication delta")?;
                }
            }
            let target_len = cache.len().saturating_add(new_terms);
            let next_cache_cap = if target_len > cache.capacity() {
                target_len.max(cache.capacity().saturating_mul(2)).max(8)
            } else {
                cache.capacity()
            };
            let cache_delta = term_cache_bytes(next_cache_cap).saturating_sub(cache_before);
            pub_delta = checked_add_bytes(pub_delta, cache_delta, "FTS term cache growth")?;

            let mut doc_index_bytes = 0usize;
            for doc in &documents {
                doc_index_bytes = checked_add_bytes(
                    doc_index_bytes,
                    vec_doc_index_heap_bytes(&doc.key.doc_index, doc.key.doc_index.capacity()),
                    "FTS BatchMeta doc_index",
                )?;
            }
            let meta_bytes = checked_add_bytes(
                checked_add_bytes(
                    std::mem::size_of::<BatchMeta>(),
                    checked_mul_bytes(
                        documents.capacity(),
                        std::mem::size_of::<DocumentMetadata>(),
                        "FTS BatchMeta docs",
                    )?,
                    "FTS BatchMeta",
                )?,
                doc_index_bytes,
                "FTS BatchMeta",
            )?;
            let cur = self.snapshot.load();
            let spine_bytes = checked_add_bytes(
                std::mem::size_of::<Snapshot>(),
                checked_mul_bytes(
                    cur.batches.tail.len().saturating_add(1),
                    std::mem::size_of::<Arc<BatchMeta>>(),
                    "FTS BatchLog spine",
                )?,
                "FTS Snapshot",
            )?;
            pub_delta = checked_add_bytes(
                pub_delta,
                checked_add_bytes(meta_bytes, spine_bytes, "FTS BatchMeta + Snapshot")?,
                "FTS publication delta",
            )?;
            reserve_bytes(Some(res), pub_delta)?;
        }

        let batch_position = batch_position.unwrap_or_else(|| self.next_position());
        let mut added = 0;
        for (term, builder) in term_builders {
            let chunk = builder.build(batch_position, with_position);
            added += std::mem::size_of::<TermSlice>() + chunk.resident_bytes();
            if !cache.contains_key(&term) {
                added += std::mem::size_of::<Arc<str>>()
                    + term.len()
                    + SKIPMAP_ENTRY_OVERHEAD
                    + std::mem::size_of::<TermSlice>();
            }
            let slot = cache.entry(term).or_insert_with_key(|term| {
                self.terms
                    .get_or_insert_with(term.clone(), TermSlice::empty_arc_swap)
                    .value()
                    .clone()
            });
            let cur = slot.load_full();
            slot.store(TermSlice::push(cur, chunk));
        }
        added += term_cache_bytes(cache.capacity()) - cache_before;
        drop(cache);
        let document_count = documents.len() as u64;
        let new_meta = Arc::new(BatchMeta {
            batch_position,
            document_position_start,
            documents,
        });
        added += new_meta.resident_bytes();
        self.bytes.fetch_add(added, Ordering::Relaxed);
        let cur = self.snapshot.load();
        debug_assert_eq!(document_position_start, cur.cumulative_doc_count);
        self.snapshot.store(Arc::new(Snapshot {
            visible_count: cur.visible_count + 1,
            batches: cur.batches.pushed(new_meta),
            cumulative_doc_count: cur.cumulative_doc_count + document_count,
            cumulative_total_tokens: cur.cumulative_total_tokens + total_tokens,
        }));
        Ok(())
    }
}

impl FtsMemIndex {
    /// Memory-accounted serial single-batch insert for query-local transient
    /// FTS indexes (`background_maintenance == false`). Pre-admits document
    /// extraction (including JSONB decode), per-analyzer / streaming JSON
    /// tokenizer scratch, posting builders, English stem cache, and atomic
    /// snapshot publication against `memory`.
    pub(crate) fn insert_batch_with_memory(
        &self,
        batch: &RecordBatch,
        row_offset: u64,
        memory: Option<&FtsSearchMemory>,
        transient_res: Option<&MemoryReservation>,
        stem_cache_charged: &mut usize,
    ) -> Result<()> {
        let Some(memory) = memory else {
            return self
                .insert_batch_with_keys(
                    batch,
                    |row_index| {
                        row_offset
                            .checked_add(row_index as u64)
                            .ok_or_else(|| Error::invalid_input("MemWAL FTS row position overflow"))
                    },
                    None,
                )
                .map(|_| ());
        };

        let st = self.state.load_full();
        let document_position_start = st.tail.doc_count();
        let resolved = self.resolve_field(batch)?;
        let (extracted_documents, extract_res) =
            resolved.documents_from_batch_with_memory(batch, Some(memory))?;

        let mut tok_guard = self
            .writer_tokenizer
            .lock()
            .expect("writer tokenizer poisoned — single-writer invariant violated");

        let builder_scratch_res = memory.reservation();
        let mut builder_budget = LocalMemoryBudget::new(&builder_scratch_res);
        let mut term_builders: FxHashMap<Arc<str>, BatchTermBuilder> = FxHashMap::default();
        let mut charged_map_bytes = 0usize;
        checked_mul_bytes(
            batch.num_rows(),
            std::mem::size_of::<DocumentMetadata>(),
            "FTS DocumentMetadata vector",
        )?;
        let mut documents =
            FtsSearchResults::<DocumentMetadata>::with_capacity(batch.num_rows(), Some(memory))?;
        let mut total_tokens: u64 = 0;
        let preserve_zero_token_documents =
            self.params.get_document_granularity().is_list_element();

        let tok_scratch_res = memory.reservation();
        const MAX_RETAINED_TOK_SCRATCH_BYTES: usize = 64 * 1024;
        for document in &extracted_documents.rows {
            let row_pos = row_offset
                .checked_add(document.row_index as u64)
                .ok_or_else(|| Error::invalid_input("MemWAL FTS row position overflow"))?;
            let document_position = document_position_start + documents.rows.len() as u64;
            let text = document.text.as_str();

            let num_tokens = if self.memory_profile.is_json {
                tok_scratch_res.free();
                match pre_admit_json_doc_scratch(text, &self.memory_profile, &tok_scratch_res)? {
                    JsonDocAdmission::ZeroTokens => 0,
                    JsonDocAdmission::Valid { isolate_jieba } => drain_doc_tokens_with_memory(
                        text,
                        document_position,
                        &mut tok_guard,
                        isolate_jieba,
                        &mut term_builders,
                        &mut charged_map_bytes,
                        &mut builder_budget,
                    )?,
                }
            } else {
                let (tok_est, isolate_jieba) =
                    self.memory_profile.text_tokenizer_scratch_bytes(text)?;
                let held = tok_scratch_res.size();
                if tok_est > held {
                    reserve_bytes(Some(&tok_scratch_res), tok_est - held)?;
                }
                drain_doc_tokens_with_memory(
                    text,
                    document_position,
                    &mut tok_guard,
                    isolate_jieba,
                    &mut term_builders,
                    &mut charged_map_bytes,
                    &mut builder_budget,
                )?
            };

            if self.memory_profile.english_stem
                && *stem_cache_charged < MAX_ENGLISH_STEM_CACHE_BYTES
                && num_tokens > 0
            {
                let remaining = MAX_ENGLISH_STEM_CACHE_BYTES - *stem_cache_charged;
                let add = (num_tokens as usize)
                    .saturating_mul(ENGLISH_STEM_CACHE_ENTRY_BYTES)
                    .min(remaining);
                if add > 0 {
                    reserve_bytes(transient_res, add)?;
                    *stem_cache_charged += add;
                }
            }

            // Reset oversized writer_tokenizer buffers BEFORE releasing tok_scratch_res
            // so high-water Token.text / LowerCaser / AsciiFolding buffers are freed.
            if text.len() > MAX_REUSED_TOKENIZER_INPUT_BYTES {
                *tok_guard = self.tokenizer_pool.template.box_clone();
            }
            if self.memory_profile.is_json
                || tok_scratch_res.size() > MAX_RETAINED_TOK_SCRATCH_BYTES
            {
                tok_scratch_res.free();
            }

            let belongs_in_corpus = preserve_zero_token_documents || num_tokens > 0;
            if belongs_in_corpus {
                let coord_bytes =
                    vec_doc_index_heap_bytes(&document.doc_index, document.doc_index.len());
                if coord_bytes > 0 {
                    builder_budget.reserve(coord_bytes)?;
                }
                let cloned_coord = document.doc_index.clone();
                let extra_coord = cloned_coord
                    .capacity()
                    .saturating_sub(document.doc_index.len())
                    .saturating_mul(std::mem::size_of::<u32>());
                if extra_coord > 0 {
                    builder_budget.reserve(extra_coord)?;
                }
                documents.push(DocumentMetadata {
                    key: DocumentKey {
                        row_position: row_pos,
                        doc_index: cloned_coord,
                    },
                    num_tokens,
                })?;
                total_tokens += num_tokens as u64;
            }
        }
        tok_scratch_res.free();
        drop(builder_budget);

        // Strict lock ordering: drop writer_tokenizer BEFORE acquiring writer_term_cache.
        drop(tok_guard);

        if documents.rows.is_empty() {
            return Ok(());
        }

        let (doc_rows, _docs_mem) = documents.into_parts();
        st.tail.append_batch_with_memory(
            document_position_start,
            doc_rows,
            total_tokens,
            term_builders,
            self.params.has_positions(),
            transient_res,
        )?;
        // Scratch reservations (`builder_scratch_res`, `_docs_mem`, `extract_res`)
        // stay live across ownership transfer and drop cleanly here.
        drop(builder_scratch_res);
        drop(extract_res);
        drop(extracted_documents);
        Ok(())
    }
}

pub(super) fn collect_query_tokens_isolated(
    text: &str,
    tokenizer: &mut Box<dyn LanceTokenizer>,
    isolate_jieba: bool,
) -> Result<Tokens> {
    if isolate_jieba {
        std::thread::scope(|s| {
            s.spawn(|| collect_query_tokens(text, tokenizer))
                .join()
                .map_err(|_| Error::internal("isolated FTS query tokenizer thread panicked"))
        })
    } else {
        Ok(collect_query_tokens(text, tokenizer))
    }
}

pub(super) fn drain_doc_tokens_with_memory(
    text: &str,
    document_position: u64,
    tokenizer: &mut Box<dyn LanceTokenizer>,
    isolate_jieba: bool,
    term_builders: &mut FxHashMap<Arc<str>, BatchTermBuilder>,
    charged_map_bytes: &mut usize,
    builder_budget: &mut LocalMemoryBudget<'_>,
) -> Result<u32> {
    let mut run = || {
        index_text_with_predicate(
            text,
            document_position,
            tokenizer.as_mut(),
            term_builders,
            |_| true,
            Some((charged_map_bytes, builder_budget)),
        )
        .map(|(num_tokens, _)| num_tokens)
    };
    if isolate_jieba {
        std::thread::scope(|s| {
            s.spawn(run).join().unwrap_or_else(|_| {
                Err(Error::internal(
                    "isolated FTS doc tokenizer thread panicked",
                ))
            })
        })
    } else {
        run()
    }
}

pub(super) fn reserve_hashmap_insert<K, V, S>(
    map: &mut HashMap<K, V, S>,
    is_new_key: bool,
    extra_value_bytes: usize,
    charged_table_bytes: &mut usize,
    res: Option<&MemoryReservation>,
) -> Result<()>
where
    K: Eq + std::hash::Hash,
    S: std::hash::BuildHasher,
{
    let Some(res) = res else {
        return Ok(());
    };
    if extra_value_bytes > 0 {
        reserve_bytes(Some(res), extra_value_bytes)?;
    }
    if !is_new_key {
        return Ok(());
    }
    if map.len() == map.capacity() {
        let next_entries = checked_add_bytes(map.len(), 1, "FTS HashMap len")?;
        let next_table = hashmap_table_bytes::<K, V>(next_entries)?;
        // Charge old and new SwissTables simultaneously across rehash,
        // matching `newest_pk_positions_with_memory`.
        reserve_bytes(Some(res), next_table)?;
        map.reserve(1);
        let old_table = *charged_table_bytes;
        *charged_table_bytes = next_table;
        if old_table > 0 {
            res.shrink(old_table.min(res.size()));
        }
    }
    Ok(())
}

pub(super) fn reserve_hashset_insert<K, S>(
    set: &mut HashSet<K, S>,
    is_new_key: bool,
    extra_key_bytes: usize,
    charged_table_bytes: &mut usize,
    res: Option<&MemoryReservation>,
) -> Result<()>
where
    K: Eq + std::hash::Hash,
    S: std::hash::BuildHasher,
{
    let Some(res) = res else {
        return Ok(());
    };
    if !is_new_key {
        return Ok(());
    }
    if extra_key_bytes > 0 {
        reserve_bytes(Some(res), extra_key_bytes)?;
    }
    if set.len() == set.capacity() {
        let next_entries = checked_add_bytes(set.len(), 1, "FTS HashSet len")?;
        let next_table = hashset_table_bytes::<K>(next_entries)?;
        // Charge old and new SwissTables simultaneously across rehash.
        reserve_bytes(Some(res), next_table)?;
        set.reserve(1);
        let old_table = *charged_table_bytes;
        *charged_table_bytes = next_table;
        if old_table > 0 {
            res.shrink(old_table.min(res.size()));
        }
    }
    Ok(())
}

/// Phrase-search the visible tail. Callers shortcut the single-token case, so
/// `tokens.len() >= 2` here. Scored with the shared corpus-wide `scorer`.
fn phrase_search_tail_unaccounted(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    tokens: &[String],
    query_groups: &[QueryPositionGroup],
    slop: u32,
    scorer: &MemBM25Scorer,
) -> Vec<FtsEntry> {
    let mut per_token_chunks: Vec<Vec<Arc<TermChunk>>> = Vec::with_capacity(tokens.len());
    for tok in tokens {
        match terms.get(tok.as_str()) {
            Some(entry) => {
                let slice = entry.value().load_full();
                let visible: Vec<Arc<TermChunk>> = slice
                    .chunks()
                    .filter(|c| c.batch_position < snap.visible_count)
                    .cloned()
                    .collect();
                if visible.is_empty() {
                    return Vec::new();
                }
                per_token_chunks.push(visible);
            }
            None => return Vec::new(),
        }
    }
    let query_weights: Vec<f32> = tokens.iter().map(|tok| scorer.query_weight(tok)).collect();
    let smallest_idx = (0..per_token_chunks.len())
        .min_by_key(|&i| {
            per_token_chunks[i]
                .iter()
                .map(|c| c.doc_count())
                .sum::<usize>()
        })
        .unwrap();

    let mut all_positions: Vec<&[u32]> = vec![&[]; tokens.len()];
    let mut frequencies = vec![0u32; tokens.len()];
    let mut results = Vec::new();
    for chunk in &per_token_chunks[smallest_idx] {
        for (doc_idx, &document_position) in chunk.row_positions.iter().enumerate() {
            let Some(pos) = chunk.positions.as_ref().map(|p| p.doc_positions(doc_idx)) else {
                continue;
            };
            all_positions[smallest_idx] = pos;
            frequencies[smallest_idx] = chunk.frequencies[doc_idx];
            let mut all_present = true;
            for (ti, chunks) in per_token_chunks.iter().enumerate() {
                if ti == smallest_idx {
                    continue;
                }
                match find_doc_in_chunks(chunks, document_position) {
                    Some((c, other_idx)) => {
                        frequencies[ti] = c.frequencies[other_idx];
                        all_positions[ti] = c
                            .positions
                            .as_ref()
                            .map(|p| p.doc_positions(other_idx))
                            .unwrap_or_default();
                    }
                    None => {
                        all_present = false;
                        break;
                    }
                }
            }
            if !all_present || !phrase_matches(&all_positions, query_groups, slop) {
                continue;
            }
            if let Some(document) = lookup_document(snap, document_position) {
                let dl = document.num_tokens;
                let score: f32 = query_weights
                    .iter()
                    .zip(&frequencies)
                    .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                    .sum();
                results.push(FtsEntry {
                    row_position: document.key.row_position,
                    doc_index: public_doc_index(&document.key.doc_index),
                    score,
                });
            }
        }
    }
    results
}

#[allow(clippy::too_many_arguments)]
pub(super) fn phrase_search_tail(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    tokens: &[String],
    query_groups: &[QueryPositionGroup],
    slop: u32,
    scorer: &MemBM25Scorer,
    memory: Option<&FtsSearchMemory>,
) -> Result<ReservedEntries> {
    if memory.is_none() {
        return Ok(ReservedEntries::unaccounted(
            phrase_search_tail_unaccounted(snap, terms, tokens, query_groups, slop, scorer),
        ));
    }
    // Gather visible chunks per query token; any missing token => no match.
    let scratch_res = memory.map(FtsSearchMemory::reservation);
    let mut per_token_chunks: Vec<Vec<Arc<TermChunk>>> = Vec::with_capacity(tokens.len());
    for tok in tokens {
        match terms.get(tok.as_str()) {
            Some(entry) => {
                let slice = entry.value().load_full();
                let visible: Vec<Arc<TermChunk>> = slice
                    .chunks()
                    .filter(|c| c.batch_position < snap.visible_count)
                    .cloned()
                    .collect();
                if visible.is_empty() {
                    return Ok(ReservedEntries::empty(memory));
                }
                if scratch_res.is_some() {
                    let bytes = checked_mul_bytes(
                        visible.capacity(),
                        std::mem::size_of::<Arc<TermChunk>>(),
                        "FTS phrase tail chunks",
                    )?;
                    reserve_bytes(scratch_res.as_ref(), bytes)?;
                }
                per_token_chunks.push(visible);
            }
            None => return Ok(ReservedEntries::empty(memory)),
        }
    }
    // Constant per token; resolved once instead of once per matched document.
    let query_weights: Vec<f32> = tokens.iter().map(|tok| scorer.query_weight(tok)).collect();
    // Drive the intersection from the rarest token to bound work.
    let smallest_idx = (0..per_token_chunks.len())
        .min_by_key(|&i| {
            per_token_chunks[i]
                .iter()
                .map(|c| c.doc_count())
                .sum::<usize>()
        })
        .unwrap();

    // Reuse position-slice and frequency buffers across candidate documents.
    let mut all_positions: Vec<&[u32]> = vec![&[]; tokens.len()];
    let mut frequencies = vec![0u32; tokens.len()];
    let mut results = ReservedEntries::empty(memory);
    for chunk in &per_token_chunks[smallest_idx] {
        for (doc_idx, &document_position) in chunk.row_positions.iter().enumerate() {
            let Some(pos) = chunk.positions.as_ref().map(|p| p.doc_positions(doc_idx)) else {
                continue;
            };
            all_positions[smallest_idx] = pos;
            frequencies[smallest_idx] = chunk.frequencies[doc_idx];
            let mut all_present = true;
            for (ti, chunks) in per_token_chunks.iter().enumerate() {
                if ti == smallest_idx {
                    continue;
                }
                match find_doc_in_chunks(chunks, document_position) {
                    Some((c, other_idx)) => {
                        frequencies[ti] = c.frequencies[other_idx];
                        all_positions[ti] = c
                            .positions
                            .as_ref()
                            .map(|p| p.doc_positions(other_idx))
                            .unwrap_or_default();
                    }
                    None => {
                        all_present = false;
                        break;
                    }
                }
            }
            if !all_present || !phrase_matches(&all_positions, query_groups, slop) {
                continue;
            }
            if let Some(document) = lookup_document(snap, document_position) {
                let dl = document.num_tokens;
                let score: f32 = query_weights
                    .iter()
                    .zip(&frequencies)
                    .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                    .sum();
                results.push(FtsEntry {
                    row_position: document.key.row_position,
                    doc_index: public_doc_index(&document.key.doc_index),
                    score,
                })?;
            }
        }
    }
    drop(scratch_res);
    Ok(results)
}

#[derive(Default, Clone)]
struct PhraseGroupDoc {
    positions: Vec<u32>,
    score: f32,
}

struct PhraseCandidate {
    positions_by_group: Vec<Vec<u32>>,
    score: f32,
}

fn merge_phrase_group<K>(
    candidates: &mut Option<HashMap<K, PhraseCandidate>>,
    group_idx: usize,
    group_count: usize,
    group_docs: HashMap<K, PhraseGroupDoc>,
    cand_res: Option<&MemoryReservation>,
) -> Result<bool>
where
    K: Eq + std::hash::Hash,
{
    let Some(current) = candidates.as_mut() else {
        if let Some(cand_res) = cand_res {
            let map_bytes = hashmap_table_bytes::<K, PhraseCandidate>(group_docs.len())?;
            let vec_shell = checked_mul_bytes(
                group_docs.len(),
                checked_mul_bytes(
                    group_count,
                    std::mem::size_of::<Vec<u32>>(),
                    "FTS phrase candidate groups",
                )?,
                "FTS phrase candidates",
            )?;
            let mut pos_bytes = 0usize;
            for d in group_docs.values() {
                pos_bytes = checked_add_bytes(
                    pos_bytes,
                    checked_mul_bytes(
                        d.positions.capacity(),
                        std::mem::size_of::<u32>(),
                        "FTS phrase positions",
                    )?,
                    "FTS phrase positions",
                )?;
            }
            reserve_bytes(
                Some(cand_res),
                checked_add_bytes(
                    checked_add_bytes(map_bytes, vec_shell, "FTS phrase merge")?,
                    pos_bytes,
                    "FTS phrase merge",
                )?,
            )?;
        }
        *candidates = Some(
            group_docs
                .into_iter()
                .map(|(doc, group_doc)| {
                    let mut positions_by_group = vec![Vec::new(); group_count];
                    positions_by_group[group_idx] = group_doc.positions;
                    (
                        doc,
                        PhraseCandidate {
                            positions_by_group,
                            score: group_doc.score,
                        },
                    )
                })
                .collect(),
        );
        return Ok(true);
    };

    if let Some(cand_res) = cand_res {
        let mut clone_bytes = 0usize;
        for doc in current.keys() {
            if let Some(group_doc) = group_docs.get(doc) {
                clone_bytes = checked_add_bytes(
                    clone_bytes,
                    checked_mul_bytes(
                        group_doc.positions.len(),
                        std::mem::size_of::<u32>(),
                        "FTS phrase clone positions",
                    )?,
                    "FTS phrase merge",
                )?;
            }
        }
        reserve_bytes(Some(cand_res), clone_bytes)?;
    }

    current.retain(|doc, candidate| {
        if let Some(group_doc) = group_docs.get(doc) {
            candidate.positions_by_group[group_idx] = group_doc.positions.clone();
            candidate.score += group_doc.score;
            true
        } else {
            false
        }
    });
    Ok(!current.is_empty())
}

pub(super) fn phrase_search_tail_groups(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    groups: &[QueryPositionGroup],
    slop: u32,
    scorer: &MemBM25Scorer,
    memory: Option<&FtsSearchMemory>,
) -> Result<ReservedEntries> {
    let cand_res = memory.map(FtsSearchMemory::reservation);
    let mut candidates: Option<HashMap<DocumentKey, PhraseCandidate>> = None;
    for (group_idx, group) in groups.iter().enumerate() {
        let (group_docs, group_res) =
            tail_phrase_group_docs(snap, terms, &group.tokens, scorer, memory)?;
        if group_docs.is_empty()
            || !merge_phrase_group(
                &mut candidates,
                group_idx,
                groups.len(),
                group_docs,
                cand_res.as_ref(),
            )?
        {
            return Ok(ReservedEntries::empty(memory));
        }
        drop(group_res);
    }

    let mut results = ReservedEntries::empty(memory);
    for (key, candidate) in candidates.unwrap_or_default() {
        if phrase_matches(&candidate.positions_by_group, groups, slop) {
            results.push(FtsEntry {
                row_position: key.row_position,
                doc_index: public_doc_index(&key.doc_index),
                score: candidate.score,
            })?;
        }
    }
    drop(cand_res);
    Ok(results)
}

fn tail_phrase_group_docs(
    snap: &Snapshot,
    terms: &SkipMap<Arc<str>, Arc<ArcSwap<TermSlice>>>,
    group: &[String],
    scorer: &MemBM25Scorer,
    memory: Option<&FtsSearchMemory>,
) -> Result<(
    HashMap<DocumentKey, PhraseGroupDoc>,
    Option<MemoryReservation>,
)> {
    let res = memory.map(FtsSearchMemory::reservation);
    let mut charged_table = 0usize;
    let mut docs: HashMap<DocumentKey, PhraseGroupDoc> = HashMap::new();
    for token in group {
        let Some(entry) = terms.get(token.as_str()) else {
            continue;
        };
        let qw = scorer.query_weight(token);
        let slice = entry.value().load_full();
        for chunk in slice.chunks() {
            if chunk.batch_position >= snap.visible_count {
                continue;
            }
            let Some(meta) = snap.batch_for(chunk.batch_position) else {
                continue;
            };
            let Some(positions) = &chunk.positions else {
                continue;
            };
            for (i, &document_position) in chunk.row_positions.iter().enumerate() {
                let Some(document) = meta.document(document_position) else {
                    continue;
                };
                let doc_pos = positions.doc_positions(i);
                if res.is_some() {
                    let is_new = !docs.contains_key(&document.key);
                    let extra_bytes = checked_add_bytes(
                        if is_new {
                            vec_doc_index_heap_bytes(
                                &document.key.doc_index,
                                document.key.doc_index.len(),
                            )
                        } else {
                            0
                        },
                        checked_mul_bytes(
                            doc_pos.len(),
                            std::mem::size_of::<u32>() * 2,
                            "FTS phrase group positions",
                        )?,
                        "FTS phrase group doc",
                    )?;
                    reserve_hashmap_insert(
                        &mut docs,
                        is_new,
                        extra_bytes,
                        &mut charged_table,
                        res.as_ref(),
                    )?;
                }
                let entry = docs.entry(document.key.clone()).or_default();
                entry.positions.extend_from_slice(doc_pos);
                let dl = document.num_tokens;
                entry.score += qw * scorer.doc_weight(chunk.frequencies[i], dl);
            }
        }
    }
    for doc in docs.values_mut() {
        doc.positions.sort_unstable();
        doc.positions.dedup();
    }
    Ok((docs, res))
}

/// Check sorted document positions against ordered phrase groups.
fn phrase_matches<T: AsRef<[u32]>>(
    positions: &[T],
    query_groups: &[QueryPositionGroup],
    slop: u32,
) -> bool {
    debug_assert_eq!(
        positions.len(),
        query_groups.len(),
        "each query group must have one document position list"
    );
    if positions.len() <= 1 {
        return positions
            .first()
            .is_some_and(|group| !group.as_ref().is_empty());
    }

    const INLINE_GROUPS: usize = 8;
    let mut inline = [0; INLINE_GROUPS];
    let mut overflow;
    let cursors = if let Some(cursors) = inline.get_mut(..positions.len()) {
        cursors
    } else {
        overflow = vec![0; positions.len()];
        &mut overflow
    };
    let slop = i64::from(slop);
    let mut left = 0;
    while left + 1 < positions.len() {
        let right = left + 1;
        let left_positions = positions[left].as_ref();
        let right_positions = positions[right].as_ref();
        let (Some(&left_pos), Some(&right_pos)) = (
            left_positions.get(cursors[left]),
            right_positions.get(cursors[right]),
        ) else {
            return false;
        };
        let left_offset = i64::from(query_groups[left].position);
        let right_offset = i64::from(query_groups[right].position);
        let left_relative = i64::from(left_pos) - left_offset;
        let right_relative = i64::from(right_pos) - right_offset;

        // For a valid pair, left <= right <= left + slop in relative
        // coordinates. A position below the required bound cannot work with
        // the other cursor's current or later positions.
        if right_relative < left_relative {
            advance_phrase_cursor(
                right_positions,
                &mut cursors[right],
                left_relative + right_offset,
            );
        } else if right_relative > left_relative + slop {
            advance_phrase_cursor(
                left_positions,
                &mut cursors[left],
                right_relative - slop + left_offset,
            );
            // Advancing the left cursor may invalidate the preceding pair.
            left = left.saturating_sub(1);
        } else {
            left = right;
        }
    }
    true
}

fn advance_phrase_cursor(positions: &[u32], cursor: &mut usize, minimum: i64) {
    *cursor += 1;
    let remaining = &positions[*cursor..];
    if remaining
        .first()
        .is_none_or(|&position| i64::from(position) >= minimum)
    {
        return;
    }

    // Bound the binary search from the current cursor, so nearby matches and
    // long runs of positions below the bound both stay cheap.
    let mut bound = 1;
    while remaining
        .get(bound)
        .is_some_and(|&position| i64::from(position) < minimum)
    {
        bound *= 2;
    }
    let start = bound / 2;
    let end = (bound + 1).min(remaining.len());
    *cursor +=
        start + remaining[start..end].partition_point(|&position| i64::from(position) < minimum);
}

/// Loosen `anchor` by `factor`, in the direction that admits *more* results
/// whatever the sign.
///
/// For a non-negative anchor this is exactly `anchor * factor`, the form this
/// has always used — `|x| == x` there, so `anchor - (1 - f) * anchor == anchor *
/// f`. The two only diverge once scores can be negative, which a boost query's
/// `positive - negative_boost * negative` makes reachable: multiplying a
/// negative anchor by a factor below one moves the threshold *up*, tightening
/// the filter rather than loosening it, and can then discard the entire top-k.
pub(super) fn relaxed_score_threshold(anchor: f32, factor: f32) -> f32 {
    anchor - (1.0 - factor) * anchor.abs()
}

/// Evaluate a query tree, combining its clauses over leaves scored by
/// `eval_leaf`.
///
/// The clause algebra is the contract the committed compound scorer applies:
/// MUST intersects and sums (`RequiredConjunctionScorer`), SHOULD sums into the
/// surviving set (`DisjunctionScore::Sum`), MUST_NOT excludes, a boost
/// subtracts `negative_boost * negative_score`, and a multi-match keeps each
/// document's best child (`DisjunctionScore::Max`). It is the same whether the
/// leaves all come from one index or from one index per column — only
/// `eval_leaf` differs.
pub(super) fn combine_compound<F>(
    expr: &FtsQueryExpr,
    memory: Option<&FtsSearchMemory>,
    eval_leaf: &F,
) -> Result<ReservedEntries>
where
    F: Fn(&FtsQueryExpr) -> Result<ReservedEntries>,
{
    match expr {
        FtsQueryExpr::Boolean {
            must,
            should,
            must_not,
        } => combine_boolean(must, should, must_not, memory, eval_leaf),
        FtsQueryExpr::Boost {
            positive,
            negative,
            negative_boost,
        } => combine_boost(
            positive,
            negative.as_deref(),
            *negative_boost,
            memory,
            eval_leaf,
        ),
        FtsQueryExpr::MultiMatch { children } => combine_multi_match(children, memory, eval_leaf),
        leaf => eval_leaf(leaf),
    }
}

fn combine_multi_match<F>(
    children: &[FtsQueryExpr],
    memory: Option<&FtsSearchMemory>,
    eval_leaf: &F,
) -> Result<ReservedEntries>
where
    F: Fn(&FtsQueryExpr) -> Result<ReservedEntries>,
{
    // A document matching several children is in several result sets and
    // comes back once, at the highest of its scores.
    let map_res = memory.map(FtsSearchMemory::reservation);
    let mut charged_table = 0usize;
    let mut best: HashMap<DocumentKey, f32> = HashMap::new();
    for child in children {
        let child_entries = combine_compound(child, memory, eval_leaf)?;
        if best.is_empty() && !child_entries.is_empty() {
            if map_res.is_some() {
                let cap_bytes = hashmap_table_bytes::<DocumentKey, f32>(child_entries.len())?;
                let delta = cap_bytes.saturating_sub(charged_table);
                if delta > 0 {
                    reserve_bytes(map_res.as_ref(), delta)?;
                    charged_table = charged_table.saturating_add(delta);
                }
            }
            best.reserve(child_entries.len());
        }
        for entry in child_entries.rows() {
            let key = entry.key();
            if map_res.is_some() && (best.len() == best.capacity() || !key.doc_index.is_empty()) {
                let is_new = !best.contains_key(&key);
                let extra = if is_new {
                    vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
                } else {
                    0
                };
                reserve_hashmap_insert(
                    &mut best,
                    is_new,
                    extra,
                    &mut charged_table,
                    map_res.as_ref(),
                )?;
            }
            best.entry(key)
                .and_modify(|score| *score = score.max(entry.score))
                .or_insert(entry.score);
        }
        drop(child_entries);
    }
    let mut out = ReservedEntries::with_capacity(best.len(), memory)?;
    for (key, score) in best {
        out.push(FtsEntry {
            row_position: key.row_position,
            doc_index: public_doc_index(&key.doc_index),
            score,
        })?;
    }
    drop(map_res);
    Ok(out)
}

fn combine_boost<F>(
    positive: &FtsQueryExpr,
    negative: Option<&FtsQueryExpr>,
    negative_boost: f32,
    memory: Option<&FtsSearchMemory>,
    eval_leaf: &F,
) -> Result<ReservedEntries>
where
    F: Fn(&FtsQueryExpr) -> Result<ReservedEntries>,
{
    let mut results = combine_compound(positive, memory, eval_leaf)?;
    let Some(neg) = negative else {
        return Ok(results);
    };
    let negative_results = combine_compound(neg, memory, eval_leaf)?;
    // Subtractive, matching the compound scorer's contract exactly:
    // `positive - negative_boost * negative_score` for a document the
    // negative clause also matches, `positive` otherwise
    // (`BoostScorer::score`). The negative *score* is needed, not just
    // membership, which is why this keeps a map rather than a set.
    //
    // Scores may go negative; only non-finite values are an error upstream
    // (`checked_score`), so nothing is clamped here.
    let neg_res = memory.map(FtsSearchMemory::reservation);
    let mut neg_charged = if neg_res.is_some() && !negative_results.is_empty() {
        let cap_bytes = hashmap_table_bytes::<DocumentKey, f32>(negative_results.len())?;
        reserve_bytes(neg_res.as_ref(), cap_bytes)?;
        cap_bytes
    } else {
        0
    };
    let mut negative_scores: HashMap<DocumentKey, f32> =
        HashMap::with_capacity(negative_results.len());
    for entry in negative_results.rows() {
        let key = entry.key();
        if neg_res.is_some()
            && (negative_scores.len() == negative_scores.capacity() || !key.doc_index.is_empty())
        {
            let is_new = !negative_scores.contains_key(&key);
            let extra = if is_new {
                vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
            } else {
                0
            };
            reserve_hashmap_insert(
                &mut negative_scores,
                is_new,
                extra,
                &mut neg_charged,
                neg_res.as_ref(),
            )?;
        }
        negative_scores.insert(key, entry.score);
    }
    drop(negative_results);
    for entry in results.rows_mut() {
        if let Some(negative) = negative_scores.get(&entry.key()) {
            entry.score -= negative_boost * negative;
        }
    }
    drop(negative_scores);
    drop(neg_res);
    Ok(results)
}

fn combine_boolean<F>(
    must: &[FtsQueryExpr],
    should: &[FtsQueryExpr],
    must_not: &[FtsQueryExpr],
    memory: Option<&FtsSearchMemory>,
    eval_leaf: &F,
) -> Result<ReservedEntries>
where
    F: Fn(&FtsQueryExpr) -> Result<ReservedEntries>,
{
    let excl_res = memory.map(FtsSearchMemory::reservation);
    let mut excl_charged = 0usize;
    let mut excluded: HashSet<DocumentKey> = HashSet::new();
    for q in must_not {
        let child = combine_compound(q, memory, eval_leaf)?;
        if excluded.is_empty() && !child.is_empty() {
            if excl_res.is_some() {
                let cap_bytes = hashset_table_bytes::<DocumentKey>(child.len())?;
                let delta = cap_bytes.saturating_sub(excl_charged);
                if delta > 0 {
                    reserve_bytes(excl_res.as_ref(), delta)?;
                    excl_charged = excl_charged.saturating_add(delta);
                }
            }
            excluded.reserve(child.len());
        }
        for entry in child.rows() {
            let key = entry.key();
            if excl_res.is_some()
                && (excluded.len() == excluded.capacity() || !key.doc_index.is_empty())
            {
                let is_new = !excluded.contains(&key);
                let extra = if is_new {
                    vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
                } else {
                    0
                };
                reserve_hashset_insert(
                    &mut excluded,
                    is_new,
                    extra,
                    &mut excl_charged,
                    excl_res.as_ref(),
                )?;
            }
            excluded.insert(key);
        }
        drop(child);
    }

    let map_res = memory.map(FtsSearchMemory::reservation);
    let mut map_charged = 0usize;
    let mut result_map: HashMap<DocumentKey, f32> = HashMap::new();

    if must.is_empty() {
        for q in should {
            let child = combine_compound(q, memory, eval_leaf)?;
            if result_map.is_empty() && !child.is_empty() {
                if map_res.is_some() {
                    let cap_bytes = hashmap_table_bytes::<DocumentKey, f32>(child.len())?;
                    let delta = cap_bytes.saturating_sub(map_charged);
                    if delta > 0 {
                        reserve_bytes(map_res.as_ref(), delta)?;
                        map_charged = map_charged.saturating_add(delta);
                    }
                }
                result_map.reserve(child.len());
            }
            for entry in child.rows() {
                let key = entry.key();
                if map_res.is_some()
                    && (result_map.len() == result_map.capacity() || !key.doc_index.is_empty())
                {
                    let is_new = !result_map.contains_key(&key);
                    let extra = if is_new {
                        vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
                    } else {
                        0
                    };
                    reserve_hashmap_insert(
                        &mut result_map,
                        is_new,
                        extra,
                        &mut map_charged,
                        map_res.as_ref(),
                    )?;
                }
                *result_map.entry(key).or_default() += entry.score;
            }
            drop(child);
        }
    } else {
        let first_results = combine_compound(&must[0], memory, eval_leaf)?;
        if !first_results.is_empty() {
            if map_res.is_some() {
                let cap_bytes = hashmap_table_bytes::<DocumentKey, f32>(first_results.len())?;
                reserve_bytes(map_res.as_ref(), cap_bytes)?;
                map_charged = cap_bytes;
            }
            result_map.reserve(first_results.len());
        }
        for entry in first_results.rows() {
            let key = entry.key();
            if map_res.is_some()
                && (result_map.len() == result_map.capacity() || !key.doc_index.is_empty())
            {
                let is_new = !result_map.contains_key(&key);
                let extra = if is_new {
                    vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
                } else {
                    0
                };
                reserve_hashmap_insert(
                    &mut result_map,
                    is_new,
                    extra,
                    &mut map_charged,
                    map_res.as_ref(),
                )?;
            }
            result_map.insert(key, entry.score);
        }
        drop(first_results);
        for q in must.iter().skip(1) {
            let child = combine_compound(q, memory, eval_leaf)?;
            let set_res = memory.map(FtsSearchMemory::reservation);
            let mut set_charged = if set_res.is_some() && !child.is_empty() {
                let cap_bytes = hashmap_table_bytes::<DocumentKey, f32>(child.len())?;
                reserve_bytes(set_res.as_ref(), cap_bytes)?;
                cap_bytes
            } else {
                0
            };
            let mut result_set: HashMap<DocumentKey, f32> = HashMap::with_capacity(child.len());
            for entry in child.rows() {
                let key = entry.key();
                if set_res.is_some()
                    && (result_set.len() == result_set.capacity() || !key.doc_index.is_empty())
                {
                    let is_new = !result_set.contains_key(&key);
                    let extra = if is_new {
                        vec_doc_index_heap_bytes(&key.doc_index, key.doc_index.capacity())
                    } else {
                        0
                    };
                    reserve_hashmap_insert(
                        &mut result_set,
                        is_new,
                        extra,
                        &mut set_charged,
                        set_res.as_ref(),
                    )?;
                }
                result_set.insert(key, entry.score);
            }
            drop(child);
            result_map.retain(|pos, score| {
                if let Some(s) = result_set.get(pos) {
                    *score += s;
                    true
                } else {
                    false
                }
            });
            drop(result_set);
            drop(set_res);
        }
        for q in should {
            let child = combine_compound(q, memory, eval_leaf)?;
            for entry in child.rows() {
                if let Some(score) = result_map.get_mut(&entry.key()) {
                    *score += entry.score;
                }
            }
            drop(child);
        }
    }

    for pos in &excluded {
        result_map.remove(pos);
    }
    drop(excluded);
    drop(excl_res);

    let mut out = ReservedEntries::with_capacity(result_map.len(), memory)?;
    for (key, score) in result_map {
        out.push(FtsEntry {
            row_position: key.row_position,
            doc_index: public_doc_index(&key.doc_index),
            score,
        })?;
    }
    drop(map_res);
    Ok(out)
}

/// Memory-accounted cross-column query evaluation returning continuous
/// reservation ownership.
pub fn search_cross_column_with_memory<F>(
    expr: &FtsQueryExpr,
    memory: Option<&FtsSearchMemory>,
    eval_leaf: F,
) -> Result<ReservedEntries>
where
    F: Fn(&str, &FtsQueryExpr) -> Result<ReservedEntries>,
{
    if expr.has_unbound_leaf() {
        return Err(Error::invalid_input(
            "cross-column full-text search needs every leaf bound to a column".to_string(),
        ));
    }
    combine_compound(expr, memory, &|leaf| {
        let Some(column) = leaf.column() else {
            return Err(Error::internal(
                "cross-column full-text search encountered unbound leaf".to_string(),
            ));
        };
        eval_leaf(column, leaf)
    })
}

impl Partition {
    /// Phrase-search by intersecting posting lists: drive from the rarest
    /// token, require every other token to contain the doc, and verify the
    /// token positions satisfy the phrase. `tokens.len() >= 2`.
    fn search_phrase_unaccounted(
        &self,
        tokens: &[String],
        query_groups: &[QueryPositionGroup],
        slop: u32,
        scorer: &MemBM25Scorer,
    ) -> Vec<FtsEntry> {
        let mut term_ids: Vec<u32> = Vec::with_capacity(tokens.len());
        let mut query_weights: Vec<f32> = Vec::with_capacity(tokens.len());
        for token in tokens {
            match self.term_id(token) {
                Some(id) => {
                    term_ids.push(id);
                    query_weights.push(scorer.query_weight(token));
                }
                None => return Vec::new(),
            }
        }
        let rarest = (0..term_ids.len())
            .min_by_key(|&i| self.postings[term_ids[i] as usize].doc_count)
            .unwrap();
        let mut cursors: Vec<PostingCursor> = term_ids
            .iter()
            .map(|&id| PostingCursor::new(self, id))
            .collect();
        let mut all_positions: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
        let mut freqs = vec![0u32; tokens.len()];
        let mut results = Vec::new();
        while let Some(doc) = cursors[rarest].cursor_doc() {
            let mut present = true;
            for ti in 0..tokens.len() {
                if ti != rarest {
                    cursors[ti].skip_to(doc);
                }
                if cursors[ti].doc() == Some(doc) {
                    freqs[ti] = cursors[ti].freq();
                    let pos = cursors[ti].positions();
                    all_positions[ti].clear();
                    all_positions[ti].extend_from_slice(pos);
                } else {
                    present = false;
                    break;
                }
            }
            if present && phrase_matches(&all_positions, query_groups, slop) {
                let dl = self.docs.num_tokens(doc);
                let score: f32 = query_weights
                    .iter()
                    .zip(&freqs)
                    .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                    .sum();
                let key = doc_set_key(&self.docs, doc);
                results.push(FtsEntry {
                    row_position: key.row_position,
                    doc_index: public_doc_index(&key.doc_index),
                    score,
                });
            }
            cursors[rarest].advance();
        }
        results
    }

    pub(super) fn search_phrase(
        &self,
        tokens: &[String],
        query_groups: &[QueryPositionGroup],
        slop: u32,
        scorer: &MemBM25Scorer,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<ReservedEntries> {
        if memory.is_none() {
            return Ok(ReservedEntries::unaccounted(
                self.search_phrase_unaccounted(tokens, query_groups, slop, scorer),
            ));
        }
        let mut term_ids: Vec<u32> = Vec::with_capacity(tokens.len());
        // Constant per token; resolved once instead of once per matched document.
        let mut query_weights: Vec<f32> = Vec::with_capacity(tokens.len());
        for token in tokens {
            match self.term_id(token) {
                Some(id) => {
                    term_ids.push(id);
                    query_weights.push(scorer.query_weight(token));
                }
                // A phrase needs every token present in this partition.
                None => return Ok(ReservedEntries::empty(memory)),
            }
        }
        let cursors_res = memory.map(FtsSearchMemory::reservation);
        if cursors_res.is_some() {
            let per_cursor = checked_add_bytes(
                std::mem::size_of::<PostingCursor<'_>>(),
                POSTING_BLOCK * 4 * std::mem::size_of::<u32>(),
                "FTS phrase cursor",
            )?;
            reserve_bytes(
                cursors_res.as_ref(),
                checked_mul_bytes(term_ids.len(), per_cursor, "FTS phrase cursors")?,
            )?;
        }
        let rarest = (0..term_ids.len())
            .min_by_key(|&i| self.postings[term_ids[i] as usize].doc_count)
            .unwrap();
        let mut cursors: Vec<PostingCursor> = term_ids
            .iter()
            .map(|&id| PostingCursor::new(self, id))
            .collect();
        // Reused across candidate docs to avoid per-doc allocation (the hot
        // phrase cost when the rarest term still has a high doc count).
        let mut all_positions: Vec<Vec<u32>> = vec![Vec::new(); tokens.len()];
        let mut freqs = vec![0u32; tokens.len()];
        let mut results = ReservedEntries::empty(memory);
        while let Some(doc) = cursors[rarest].cursor_doc() {
            let mut present = true;
            for ti in 0..tokens.len() {
                if ti != rarest {
                    cursors[ti].skip_to(doc);
                }
                if cursors[ti].doc() == Some(doc) {
                    let freq = cursors[ti].freq();
                    freqs[ti] = freq;
                    let freq_usize = freq as usize;
                    // Pre-admit BOTH cursor `pos_scratch` growth and destination
                    // `all_positions[ti]` growth BEFORE decoding `positions()`.
                    let scratch_cap = cursors[ti].pos_scratch_capacity();
                    if freq_usize > scratch_cap {
                        let next_cap = freq_usize.checked_next_power_of_two().unwrap_or(freq_usize);
                        let extra = checked_mul_bytes(
                            next_cap - scratch_cap,
                            std::mem::size_of::<u32>() * 2,
                            "FTS phrase cursor pos_scratch",
                        )?;
                        reserve_bytes(cursors_res.as_ref(), extra)?;
                    }
                    let dst_cap = all_positions[ti].capacity();
                    if freq_usize > dst_cap {
                        let next_cap = freq_usize.checked_next_power_of_two().unwrap_or(freq_usize);
                        let extra = checked_mul_bytes(
                            next_cap - dst_cap,
                            std::mem::size_of::<u32>() * 2,
                            "FTS phrase positions",
                        )?;
                        reserve_bytes(cursors_res.as_ref(), extra)?;
                    }
                    let pos = cursors[ti].positions();
                    all_positions[ti].clear();
                    all_positions[ti].extend_from_slice(pos);
                } else {
                    present = false;
                    break;
                }
            }
            if present && phrase_matches(&all_positions, query_groups, slop) {
                let dl = self.docs.num_tokens(doc);
                let score: f32 = query_weights
                    .iter()
                    .zip(&freqs)
                    .map(|(&qw, &f)| qw * scorer.doc_weight(f, dl))
                    .sum();
                let key = doc_set_key(&self.docs, doc);
                results.push(FtsEntry {
                    row_position: key.row_position,
                    doc_index: public_doc_index(&key.doc_index),
                    score,
                })?;
            }
            cursors[rarest].advance();
        }
        drop(cursors);
        drop(cursors_res);
        Ok(results)
    }

    pub(super) fn search_phrase_groups(
        &self,
        groups: &[QueryPositionGroup],
        slop: u32,
        scorer: &MemBM25Scorer,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<ReservedEntries> {
        let cand_res = memory.map(FtsSearchMemory::reservation);
        let mut candidates: Option<HashMap<u32, PhraseCandidate>> = None;
        for (group_idx, group) in groups.iter().enumerate() {
            let (group_docs, group_res) = self.phrase_group_docs(&group.tokens, scorer, memory)?;
            if group_docs.is_empty()
                || !merge_phrase_group(
                    &mut candidates,
                    group_idx,
                    groups.len(),
                    group_docs,
                    cand_res.as_ref(),
                )?
            {
                return Ok(ReservedEntries::empty(memory));
            }
            drop(group_res);
        }

        let mut results = ReservedEntries::empty(memory);
        for (doc, candidate) in candidates.unwrap_or_default() {
            if phrase_matches(&candidate.positions_by_group, groups, slop) {
                results.push(FtsEntry {
                    row_position: self.docs.row_id(doc),
                    doc_index: public_doc_index(&self.docs.doc_index(doc)),
                    score: candidate.score,
                })?;
            }
        }
        drop(cand_res);
        Ok(results)
    }

    fn phrase_group_docs(
        &self,
        group: &[String],
        scorer: &MemBM25Scorer,
        memory: Option<&FtsSearchMemory>,
    ) -> Result<(HashMap<u32, PhraseGroupDoc>, Option<MemoryReservation>)> {
        let res = memory.map(FtsSearchMemory::reservation);
        if res.is_some() {
            reserve_bytes(res.as_ref(), POSTING_BLOCK * 4 * std::mem::size_of::<u32>())?;
        }
        let mut charged_table = 0usize;
        let mut docs: HashMap<u32, PhraseGroupDoc> = HashMap::new();
        for token in group {
            let Some(term_id) = self.term_id(token) else {
                continue;
            };
            let qw = scorer.query_weight(token);
            let mut cursor = PostingCursor::new(self, term_id);
            while let Some(doc) = cursor.cursor_doc() {
                let freq = cursor.freq();
                let dl = self.docs.num_tokens(doc);
                if res.is_some() {
                    let freq_usize = freq as usize;
                    let scratch_cap = cursor.pos_scratch_capacity();
                    if freq_usize > scratch_cap {
                        let next_cap = freq_usize.checked_next_power_of_two().unwrap_or(freq_usize);
                        let scratch_extra = checked_mul_bytes(
                            next_cap - scratch_cap,
                            std::mem::size_of::<u32>() * 2,
                            "FTS phrase group cursor pos_scratch",
                        )?;
                        reserve_bytes(res.as_ref(), scratch_extra)?;
                    }
                    let is_new = !docs.contains_key(&doc);
                    let (cur_len, cur_cap) = docs
                        .get(&doc)
                        .map_or((0, 0), |d| (d.positions.len(), d.positions.capacity()));
                    let needed =
                        checked_add_bytes(cur_len, freq_usize, "FTS phrase group positions len")?;
                    let extra = if needed > cur_cap {
                        let next_cap = needed.checked_next_power_of_two().unwrap_or(needed);
                        checked_mul_bytes(
                            next_cap - cur_cap,
                            std::mem::size_of::<u32>() * 2,
                            "FTS phrase group positions",
                        )?
                    } else {
                        0
                    };
                    reserve_hashmap_insert(
                        &mut docs,
                        is_new,
                        extra,
                        &mut charged_table,
                        res.as_ref(),
                    )?;
                }
                let positions = cursor.positions();
                let entry = docs.entry(doc).or_default();
                entry.positions.extend_from_slice(positions);
                entry.score += qw * scorer.doc_weight(freq, dl);
                cursor.advance();
            }
        }
        for doc in docs.values_mut() {
            doc.positions.sort_unstable();
            doc.positions.dedup();
        }
        Ok((docs, res))
    }
}
