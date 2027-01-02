// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use std::cell::LazyCell;

pub fn doc_index_storage_column(rank: usize) -> String {
    format!("{DOC_INDEX_STORAGE_PREFIX}{rank}")
}

pub fn document_coordinate_rank(schema: &arrow_schema::Schema) -> usize {
    (0..)
        .take_while(|rank| {
            schema
                .column_with_name(&doc_index_storage_column(*rank))
                .is_some()
        })
        .count()
}

pub fn flat_full_text_search(
    batches: &[&RecordBatch],
    doc_col: &str,
    query: &str,
    tokenizer: Option<Box<dyn LanceTokenizer>>,
) -> Result<Vec<u64>> {
    if batches.is_empty() {
        return Ok(vec![]);
    }

    let (query, phrase_slop) = match phrase_query_text(query) {
        Some(query) => (query, Some(0)),
        None => (query, None),
    };

    match batches[0][doc_col].data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            do_flat_full_text_search(batches, doc_col, query, tokenizer, phrase_slop)
        }
        DataType::List(_) => {
            do_flat_full_text_search_list::<i32>(batches, doc_col, query, tokenizer, phrase_slop)
        }
        DataType::LargeList(_) => {
            do_flat_full_text_search_list::<i64>(batches, doc_col, query, tokenizer, phrase_slop)
        }
        data_type => Err(Error::invalid_input(format!(
            "unsupported data type {} for inverted index",
            data_type
        ))),
    }
}

pub(super) fn do_flat_full_text_search(
    batches: &[&RecordBatch],
    doc_col: &str,
    query: &str,
    tokenizer: Option<Box<dyn LanceTokenizer>>,
    phrase_slop: Option<u32>,
) -> Result<Vec<u64>> {
    let mut results = Vec::new();
    let mut tokenizer =
        tokenizer.unwrap_or_else(|| InvertedIndexParams::default().build().unwrap());
    let query_tokens = try_collect_query_tokens(query, &mut tokenizer)?;
    let query_groups = LazyCell::new(|| query_position_groups(&query_tokens, true));

    for batch in batches {
        let row_id_array = batch[fts_identity_column_of(batch)].as_primitive::<UInt64Type>();
        let doc_array = &batch[doc_col];
        for (doc, row_id) in iter_str_array(doc_array).zip(row_id_array.values()) {
            let Some(doc) = doc else {
                continue;
            };
            let matches = if let Some(slop) = phrase_slop {
                document_matches_flat_phrase(
                    doc,
                    &mut tokenizer,
                    &query_tokens,
                    &query_groups,
                    slop,
                )?
            } else {
                has_query_token(doc, &mut tokenizer, &query_tokens)
            };
            if matches {
                results.push(*row_id);
            }
        }
    }

    Ok(results)
}

pub(super) fn do_flat_full_text_search_list<ListOffset: OffsetSizeTrait>(
    batches: &[&RecordBatch],
    doc_col: &str,
    query: &str,
    tokenizer: Option<Box<dyn LanceTokenizer>>,
    phrase_slop: Option<u32>,
) -> Result<Vec<u64>> {
    let mut results = Vec::new();
    let mut tokenizer =
        tokenizer.unwrap_or_else(|| InvertedIndexParams::default().build().unwrap());
    let query_tokens = try_collect_query_tokens(query, &mut tokenizer)?;
    let query_groups = LazyCell::new(|| query_position_groups(&query_tokens, true));

    for batch in batches {
        let row_id_array = batch[fts_identity_column_of(batch)].as_primitive::<UInt64Type>();
        let doc_array = batch[doc_col].as_list::<ListOffset>();
        match doc_array.value_type() {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {}
            data_type => {
                return Err(Error::invalid_input(format!(
                    "unsupported list item data type {} for inverted index",
                    data_type
                )));
            }
        }
        for i in 0..row_id_array.len() {
            if doc_array.is_null(i) {
                continue;
            }
            let elements = doc_array.value(i);
            let matches = if let Some(slop) = phrase_slop {
                let document = iter_str_array(elements.as_ref())
                    .flatten()
                    .collect::<Vec<_>>()
                    .join(" ");
                document_matches_flat_phrase(
                    &document,
                    &mut tokenizer,
                    &query_tokens,
                    &query_groups,
                    slop,
                )?
            } else {
                iter_str_array(elements.as_ref())
                    .flatten()
                    .any(|element| has_query_token(element, &mut tokenizer, &query_tokens))
            };
            if matches {
                results.push(row_id_array.value(i));
            }
        }
    }

    Ok(results)
}

fn document_matches_flat_phrase(
    document: &str,
    tokenizer: &mut Box<dyn LanceTokenizer>,
    query_tokens: &Tokens,
    query_groups: &[Vec<usize>],
    slop: u32,
) -> Result<bool> {
    let mut document_positions = (0..query_tokens.len())
        .map(|_| Vec::new())
        .collect::<Vec<_>>();
    let mut stream = tokenizer.token_stream_for_doc(document);
    while let Some(token) = stream.next() {
        let position = u32::try_from(token.position).map_err(|_| {
            Error::invalid_input(format!(
                "flat FTS token position exceeds u32: {}",
                token.position
            ))
        })?;
        for (query_index, positions) in document_positions.iter_mut().enumerate() {
            if query_tokens.get_token(query_index) == token.text {
                positions.push(position);
            }
        }
    }
    Ok(phrase_matches_positions(
        query_tokens,
        query_groups,
        &document_positions,
        slop,
    ))
}

pub(super) const FLAT_ALL_TOKENS_COL: &str = "all_tokens";
pub(super) const FLAT_QUERY_TOKEN_COUNTS_COL: &str = "query_token_counts";
pub(super) const FLAT_PHRASE_MATCH_COL: &str = "phrase_match";

static FLAT_ALL_TOKENS_FIELD: LazyLock<Arc<Field>> =
    LazyLock::new(|| Arc::new(Field::new(FLAT_ALL_TOKENS_COL, DataType::UInt64, false)));
static FLAT_QUERY_TOKEN_COUNTS_ITEM_FIELD: LazyLock<Arc<Field>> =
    LazyLock::new(|| Arc::new(Field::new("item", DataType::UInt64, true)));
static FLAT_PHRASE_MATCH_FIELD: LazyLock<Arc<Field>> =
    LazyLock::new(|| Arc::new(Field::new(FLAT_PHRASE_MATCH_COL, DataType::Boolean, false)));

#[doc(hidden)]
pub fn phrase_matches_positions(
    query_tokens: &Tokens,
    query_groups: &[Vec<usize>],
    document_positions: &[Vec<u32>],
    slop: u32,
) -> bool {
    debug_assert_eq!(query_tokens.len(), document_positions.len());
    phrase_matches_positions_by(
        query_tokens,
        query_groups,
        |slot| document_positions[slot].as_slice(),
        slop,
    )
}

pub(super) fn phrase_matches_positions_by<'a>(
    query_tokens: &Tokens,
    query_groups: &[Vec<usize>],
    positions: impl Fn(usize) -> &'a [u32],
    slop: u32,
) -> bool {
    let Some(first_group) = query_groups.first() else {
        return false;
    };
    // Same-position tokens are alternatives, just like the indexed posting unions.
    let mut candidates = first_group
        .iter()
        .flat_map(|index| positions(*index))
        .copied()
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return false;
    }

    for groups in query_groups.windows(2) {
        let Some(query_delta) = query_tokens
            .position(groups[1][0])
            .checked_sub(query_tokens.position(groups[0][0]))
        else {
            return false;
        };
        let mut next_candidates = Vec::new();
        for &position in groups[1].iter().flat_map(|index| positions(*index)) {
            let position = u64::from(position);
            if candidates.iter().any(|candidate| {
                let least = u64::from(*candidate) + u64::from(query_delta);
                least <= position && position <= least + u64::from(slop)
            }) {
                next_candidates.push(position as u32);
            }
        }
        if next_candidates.is_empty() {
            return false;
        }
        candidates = next_candidates;
    }
    true
}

/// If we accumulate this many bytes we warn the user they probably want to use an FTS index instead.
pub(super) const BYTES_ACCUMULATED_WARNING_THRESHOLD: u64 = 1024 * 1024 * 1024; // 1GB

/// Streams batches of token counts without retaining the input corpus
///
/// The resulting batch will have three columns:
/// - row_id: the row id of the document
/// - all_tokens: the BM25 document length, discounting code identifier overlaps
/// - query_token_counts: a fixed size list of the count of each query token in the document
///
pub(super) fn tokenize_and_count(
    input: impl Stream<Item = DataFusionResult<RecordBatch>> + Send + 'static,
    tokenizer: Box<dyn LanceTokenizer>,
    query_tokens: Arc<Tokens>,
    doc_col_idx: usize,
    elapsed_compute: Option<Time>,
    coordinate_rank: usize,
    phrase_slop: Option<u32>,
) -> SendableRecordBatchStream {
    let discount_overlaps = tokenizer.discount_overlaps();
    let mut output_fields: Vec<Arc<Field>> = vec![ROW_ADDR_SCHEMA.fields()[0].clone()];
    output_fields.extend((0..coordinate_rank).map(|rank| {
        Arc::new(Field::new(
            doc_index_storage_column(rank),
            DataType::UInt32,
            false,
        ))
    }));
    output_fields.extend([
        FLAT_ALL_TOKENS_FIELD.clone(),
        Arc::new(Field::new(
            FLAT_QUERY_TOKEN_COUNTS_COL,
            DataType::FixedSizeList(
                FLAT_QUERY_TOKEN_COUNTS_ITEM_FIELD.clone(),
                query_tokens.len() as i32,
            ),
            false,
        )),
    ]);
    if phrase_slop.is_some() {
        output_fields.push(FLAT_PHRASE_MATCH_FIELD.clone());
    }
    let output_schema = Arc::new(Schema::new(output_fields));
    let output_schema_clone = output_schema.clone();
    let query_token_indices = Arc::new(query_token_indices(query_tokens.as_ref()));
    let query_groups = Arc::new(query_position_groups(
        query_tokens.as_ref(),
        phrase_slop.is_some(),
    ));
    let batches = input
        .map(move |batch| {
            let mut tokenizer = tokenizer.box_clone();
            let output_schema = output_schema.clone();
            let query_tokens = query_tokens.clone();
            let query_token_indices = query_token_indices.clone();
            let query_groups = query_groups.clone();
            let elapsed_compute = elapsed_compute.clone();
            spawn_cpu(move || {
                // Time the per-batch CPU work so callers can attribute it to
                // `elapsed_compute` on a metric handle (the spawn_cpu worker
                // thread is invisible to the caller's poll timer otherwise).
                let start = std::time::Instant::now();
                let batch = batch?;
                let row_id_array = batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();
                let input_doc_indices = (0..coordinate_rank)
                    .map(|rank| {
                        let column_name = doc_index_storage_column(rank);
                        batch
                            .column_by_name(&column_name)
                            .ok_or_else(|| {
                                datafusion_common::DataFusionError::Internal(format!(
                                    "flat ListElement FTS is missing {column_name}"
                                ))
                            })
                            .map(|column| column.as_primitive::<UInt32Type>())
                    })
                    .collect::<DataFusionResult<Vec<_>>>()?;
                let mut row_ids = UInt64Builder::with_capacity(batch.num_rows());
                let mut doc_indices = (0..coordinate_rank)
                    .map(|_| UInt32Builder::with_capacity(batch.num_rows()))
                    .collect::<Vec<_>>();
                let mut all_token_counts = UInt64Builder::with_capacity(batch.num_rows());
                let mut query_token_counts = FixedSizeListBuilder::with_capacity(
                    UInt64Builder::with_capacity(batch.num_rows() * query_tokens.len()),
                    query_tokens.len() as i32,
                    batch.num_rows(),
                );
                let mut temp_query_token_counts = Vec::with_capacity(query_tokens.len());
                let mut temp_query_positions = (0..query_tokens.len())
                    .map(|_| Vec::new())
                    .collect::<Vec<_>>();
                let mut phrase_matches = phrase_slop
                    .map(|_| BooleanBuilder::with_capacity(batch.num_rows()));
                let mut count_text = |doc: &str,
                                      temp_query_token_counts: &mut Vec<u64>|
                 -> DataFusionResult<(u64, bool)> {
                    for positions in &mut temp_query_positions {
                        positions.clear();
                    }
                    let mut stream = tokenizer.token_stream_for_doc(doc);
                    let mut all_tokens = 0;
                    let mut last_position = None;
                    while let Some(token) = stream.next() {
                        if !discount_overlaps || last_position != Some(token.position) {
                            all_tokens += 1;
                        }
                        last_position = Some(token.position);
                        if let Some(token_indices) = query_token_indices.get(&token.text) {
                            for token_index in token_indices {
                                temp_query_token_counts[*token_index] += 1;
                                if phrase_slop.is_some() {
                                    temp_query_positions[*token_index].push(
                                        u32::try_from(token.position).map_err(|_| {
                                            datafusion_common::DataFusionError::Execution(format!(
                                                "flat FTS token position exceeds u32: {}",
                                                token.position
                                            ))
                                        })?,
                                    );
                                }
                            }
                        }
                    }
                    let matches = phrase_slop.is_none_or(|slop| {
                        phrase_matches_positions(
                            query_tokens.as_ref(),
                            &query_groups,
                            &temp_query_positions,
                            slop,
                        )
                    });
                    Ok((all_tokens, matches))
                };
                let mut append_counts = |row_index: usize,
                                         row_id: u64,
                                         all_tokens: u64,
                                         temp_query_token_counts: &[u64],
                                         phrase_match: bool|
                 -> DataFusionResult<()> {
                        row_ids.append_value(row_id);
                        for (builder, input) in
                            doc_indices.iter_mut().zip(input_doc_indices.iter())
                        {
                            builder.append_value(input.value(row_index));
                        }
                        all_token_counts.append_value(all_tokens);
                        for count in temp_query_token_counts.iter().copied() {
                            query_token_counts.values().append_value(count);
                        }
                        query_token_counts.append(true);
                        if let Some(builder) = phrase_matches.as_mut() {
                            builder.append_value(phrase_match);
                        }
                        Ok(())
                    };
                match batch.column(doc_col_idx).data_type() {
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                        let doc_iter = iter_str_array(batch.column(doc_col_idx));
                        for (row_index, (doc, row_id)) in
                            doc_iter.zip(row_id_array.values().iter()).enumerate()
                        {
                            temp_query_token_counts.clear();
                            temp_query_token_counts
                                .extend(std::iter::repeat_n(0, query_tokens.len()));

                            let (all_tokens, phrase_match) = match doc {
                                Some(doc) => count_text(doc, &mut temp_query_token_counts)?,
                                None => (0, false),
                            };
                            if coordinate_rank > 0 || all_tokens > 0 {
                                append_counts(
                                    row_index,
                                    *row_id,
                                    all_tokens,
                                    &temp_query_token_counts,
                                    phrase_match,
                                )?;
                            }
                        }
                    }
                    DataType::List(_) => {
                        if coordinate_rank != 0 {
                            return DataFusionResult::Err(
                                datafusion_common::DataFusionError::Internal(
                                    "ListElement flat FTS input must be expanded to string documents"
                                        .to_string(),
                                ),
                            );
                        }
                        tokenize_and_count_list::<i32>(
                            batch.column(doc_col_idx),
                            row_id_array,
                            &mut count_text,
                            &mut append_counts,
                            &mut temp_query_token_counts,
                            query_tokens.len(),
                            phrase_slop.is_some(),
                        )?;
                    }
                    DataType::LargeList(_) => {
                        if coordinate_rank != 0 {
                            return DataFusionResult::Err(
                                datafusion_common::DataFusionError::Internal(
                                    "ListElement flat FTS input must be expanded to string documents"
                                        .to_string(),
                                ),
                            );
                        }
                        tokenize_and_count_list::<i64>(
                            batch.column(doc_col_idx),
                            row_id_array,
                            &mut count_text,
                            &mut append_counts,
                            &mut temp_query_token_counts,
                            query_tokens.len(),
                            phrase_slop.is_some(),
                        )?;
                    }
                    data_type => {
                        return DataFusionResult::Err(datafusion_common::DataFusionError::Execution(
                            format!("unsupported data type {} for flat full text search", data_type),
                        ));
                    }
                }
                let row_ids = row_ids.finish();
                let doc_indices = doc_indices
                    .into_iter()
                    .map(|mut builder| builder.finish())
                    .collect::<Vec<_>>();
                let all_token_counts = all_token_counts.finish();
                let query_token_counts = query_token_counts.finish();
                let mut columns = vec![Arc::new(row_ids) as ArrayRef];
                for doc_indices in doc_indices {
                    columns.push(Arc::new(doc_indices) as ArrayRef);
                }
                columns.extend([
                    Arc::new(all_token_counts) as ArrayRef,
                    Arc::new(query_token_counts) as ArrayRef,
                ]);
                if let Some(mut builder) = phrase_matches {
                    columns.push(Arc::new(builder.finish()) as ArrayRef);
                }
                let result_batch = RecordBatch::try_new(output_schema, columns)?;
                if let Some(t) = &elapsed_compute {
                    t.add_duration(start.elapsed());
                }
                DataFusionResult::Ok(result_batch)
            })
        })
        .buffered(get_num_compute_intensive_cpus());

    Box::pin(RecordBatchStreamAdapter::new(output_schema_clone, batches))
}

pub(super) fn tokenize_and_count_list<ListOffset: OffsetSizeTrait>(
    doc_col: &ArrayRef,
    row_id_array: &arrow_array::PrimitiveArray<UInt64Type>,
    count_text: &mut impl FnMut(&str, &mut Vec<u64>) -> DataFusionResult<(u64, bool)>,
    append_counts: &mut impl FnMut(usize, u64, u64, &[u64], bool) -> DataFusionResult<()>,
    temp_query_token_counts: &mut Vec<u64>,
    query_tokens_len: usize,
    match_phrase: bool,
) -> DataFusionResult<()> {
    let doc_array = doc_col.as_list::<ListOffset>();
    match doc_array.value_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {}
        data_type => {
            return Err(datafusion_common::DataFusionError::Execution(format!(
                "unsupported list item data type {} for flat full text search",
                data_type
            )));
        }
    }

    for i in 0..row_id_array.len() {
        temp_query_token_counts.clear();
        temp_query_token_counts.extend(std::iter::repeat_n(0, query_tokens_len));
        let mut all_tokens = 0;
        let mut phrase_match = false;
        if !doc_array.is_null(i) {
            let elements = doc_array.value(i);
            if match_phrase {
                let mut document = String::new();
                for element in iter_str_array(elements.as_ref()).flatten() {
                    if !document.is_empty() {
                        document.push(' ');
                    }
                    document.push_str(element);
                }
                (all_tokens, phrase_match) = count_text(&document, temp_query_token_counts)?;
            } else {
                for element in iter_str_array(elements.as_ref()).flatten() {
                    all_tokens += count_text(element, temp_query_token_counts)?.0;
                }
            }
        }
        if all_tokens > 0 {
            append_counts(
                i,
                row_id_array.value(i),
                all_tokens,
                temp_query_token_counts,
                phrase_match,
            )?;
        }
    }

    Ok(())
}

/// One chunk's worth of blended per-row BM25F scoring inputs: everything a flat
/// `combined_fields` scan retains until the corpus statistics are complete.
/// `8 + 4·(1 + t)` bytes per row for `t` terms, independent of the column count.
pub(in super::super) struct BlendedRows {
    /// `_rowid` of every retained row.
    pub(in super::super) row_ids: Vec<u64>,
    /// `dl'(d) = Σ_f w_f · dl_f(d)`, one per retained row.
    pub(in super::super) doc_lengths: Vec<f32>,
    /// `tf'(t, d) = Σ_f w_f · tf_f(t, d)`, `num_terms`-strided by row.
    pub(in super::super) term_freqs: Vec<f32>,
}

/// Count the query tokens in every target column of a flat batch stream and blend
/// them into per-row BM25F scoring inputs.
///
/// Unlike [`tokenize_and_count`], this walks all target columns in one pass,
/// since a row may be empty in one field and populated in another. The
/// per-column counts are dropped with each batch once blended; only the
/// fixed-size [`FlatFieldStats`] needs them, so it is folded here, gated by
/// `stats_masks`.
///
/// Every non-empty row is folded into the statistics, but only a row that can
/// score is retained: one `emit_mask` selects and that holds a query term (every
/// query term when `require_all_terms`). So the retained memory tracks the
/// matches, not the scanned rows.
#[allow(clippy::too_many_arguments)]
pub(in super::super) async fn tokenize_and_blend_multi(
    input: impl Stream<Item = DataFusionResult<RecordBatch>> + Send,
    tokenizer: Box<dyn LanceTokenizer>,
    query_tokens: Arc<Tokens>,
    doc_col_indices: Arc<Vec<usize>>,
    weights: Arc<Vec<f32>>,
    stats_masks: Arc<Vec<Arc<RowAddrMask>>>,
    emit_mask: Option<Arc<RowAddrMask>>,
    require_all_terms: bool,
    elapsed_compute: Option<Time>,
) -> DataFusionResult<(Vec<BlendedRows>, FlatFieldStats)> {
    let num_columns = doc_col_indices.len();
    let num_terms = query_tokens.len();
    let retained_bytes_per_row = (size_of::<u64>() + (1 + num_terms) * size_of::<f32>()) as u64;
    let query_token_indices = Arc::new(query_token_indices(query_tokens.as_ref()));
    let bytes_accumulated = Arc::new(AtomicU64::new(0));
    let bytes_warning_emitted = Arc::new(AtomicBool::new(false));

    let tasks = input
        .map(move |batch| {
            let mut tokenizer = tokenizer.box_clone();
            let query_token_indices = query_token_indices.clone();
            let doc_col_indices = doc_col_indices.clone();
            let weights = weights.clone();
            let stats_masks = stats_masks.clone();
            let emit_mask = emit_mask.clone();
            let bytes_accumulated = bytes_accumulated.clone();
            let bytes_warning_emitted = bytes_warning_emitted.clone();
            let elapsed_compute = elapsed_compute.clone();
            spawn_cpu(move || {
                let start = std::time::Instant::now();
                let batch = batch?;
                let num_rows = batch.num_rows();
                let row_id_array = batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();

                // Dense `(row, column)`-strided scratch, freed with the batch:
                // whether a row is retained depends on all of its columns, so every
                // column is counted before any row is filtered.
                let mut all_tokens = vec![0u64; num_rows * num_columns];
                let mut counts = vec![0u64; num_rows * num_columns * num_terms];
                for (column_slot, doc_col_idx) in doc_col_indices.iter().enumerate() {
                    count_column_into(
                        batch.column(*doc_col_idx),
                        num_columns,
                        num_terms,
                        column_slot,
                        &mut tokenizer,
                        &query_token_indices,
                        &mut all_tokens,
                        &mut counts,
                    )?;
                }

                let mut blended = BlendedRows {
                    row_ids: Vec::with_capacity(num_rows),
                    doc_lengths: Vec::with_capacity(num_rows),
                    term_freqs: Vec::with_capacity(num_rows * num_terms),
                };
                let mut stats = FlatFieldStats::zeros(num_columns, num_terms);
                let counts_stride = num_columns * num_terms;
                for row in 0..num_rows {
                    let lengths = &all_tokens[row * num_columns..(row + 1) * num_columns];
                    // Empty in every target column: `dl' == 0` and `tf' == 0`, so the
                    // row cannot score. Dropping it here also keeps it out of the
                    // corpus statistics, matching the indexed side (a row absent from
                    // every field's DocSet contributes to no `docCount_f`).
                    if lengths.iter().all(|length| *length == 0) {
                        continue;
                    }
                    let row_id = row_id_array.value(row);
                    let row_counts = &counts[row * counts_stride..(row + 1) * counts_stride];
                    stats.fold_row(row_id, &stats_masks, lengths, row_counts);
                    if emit_mask.as_ref().is_some_and(|mask| !mask.selected(row_id)) {
                        continue;
                    }

                    // Accumulate in column-slot order. f32 addition is not
                    // associative, so this order is part of the contract: it keeps
                    // the scores identical to summing the same contributions
                    // downstream from a materialized breakdown.
                    let terms_start = blended.term_freqs.len();
                    blended.term_freqs.resize(terms_start + num_terms, 0.0);
                    let term_freqs = &mut blended.term_freqs[terms_start..];
                    let mut doc_length = 0f32;
                    for (column, weight) in weights.iter().enumerate() {
                        doc_length += weight * lengths[column] as f32;
                        let base = column * num_terms;
                        for (term, tf) in term_freqs.iter_mut().enumerate() {
                            *tf += weight * row_counts[base + term] as f32;
                        }
                    }
                    // `And` spans the virtual field, so it checks the blended `tf'`.
                    let matches = if require_all_terms {
                        term_freqs.iter().all(|tf| *tf > 0.0)
                    } else {
                        term_freqs.iter().any(|tf| *tf > 0.0)
                    };
                    if !matches {
                        blended.term_freqs.truncate(terms_start);
                        continue;
                    }
                    blended.row_ids.push(row_id);
                    blended.doc_lengths.push(doc_length);
                }

                let bytes_accumulated = bytes_accumulated.fetch_add(
                    blended.row_ids.len() as u64 * retained_bytes_per_row,
                    Ordering::Relaxed,
                );
                if bytes_accumulated > BYTES_ACCUMULATED_WARNING_THRESHOLD
                    && !bytes_warning_emitted.swap(true, Ordering::Relaxed)
                {
                    tracing::warn!(
                        "Flat combined_fields search is accumulating a large number of bytes.  Consider indexing every target column instead."
                    );
                }
                if let Some(t) = &elapsed_compute {
                    t.add_duration(start.elapsed());
                }
                DataFusionResult::Ok((blended, stats))
            })
        })
        .buffered(get_num_compute_intensive_cpus());

    // Folded incrementally rather than collected and concatenated: the retained
    // rows are already the whole accumulation, so a second contiguous copy would
    // double the peak for nothing.
    let mut tasks = std::pin::pin!(tasks);
    let mut chunks = Vec::new();
    // Seeded rather than taken from the first batch so that a scan with no batches
    // at all still reports statistics, as all-zero totals.
    let mut totals = FlatFieldStats::zeros(num_columns, num_terms);
    while let Some(counted) = tasks.next().await {
        let (blended, stats) = counted?;
        totals.merge(stats);
        chunks.push(blended);
    }
    Ok((chunks, totals))
}

/// Fold per-column corpus statistics for a flat `combined_fields` stream without
/// retaining per-row blended scores or candidate arrays.
#[allow(clippy::too_many_arguments)]
pub(in super::super) async fn collect_flat_stats_multi(
    input: impl Stream<Item = DataFusionResult<RecordBatch>> + Send,
    tokenizer: Box<dyn LanceTokenizer>,
    query_tokens: Arc<Tokens>,
    doc_col_indices: Arc<Vec<usize>>,
    stats_masks: Arc<Vec<Arc<RowAddrMask>>>,
    elapsed_compute: Option<Time>,
) -> DataFusionResult<FlatFieldStats> {
    let num_columns = doc_col_indices.len();
    let num_terms = query_tokens.len();
    let query_token_indices = Arc::new(query_token_indices(query_tokens.as_ref()));

    let tasks = input
        .map(move |batch| {
            let mut tokenizer = tokenizer.box_clone();
            let query_token_indices = query_token_indices.clone();
            let doc_col_indices = doc_col_indices.clone();
            let stats_masks = stats_masks.clone();
            let elapsed_compute = elapsed_compute.clone();
            spawn_cpu(move || {
                let start = std::time::Instant::now();
                let batch = batch?;
                let num_rows = batch.num_rows();
                let row_id_array =
                    batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();

                let mut all_tokens = vec![0u64; num_rows * num_columns];
                let mut counts = vec![0u64; num_rows * num_columns * num_terms];
                for (column_slot, doc_col_idx) in doc_col_indices.iter().enumerate() {
                    count_column_into(
                        batch.column(*doc_col_idx),
                        num_columns,
                        num_terms,
                        column_slot,
                        &mut tokenizer,
                        &query_token_indices,
                        &mut all_tokens,
                        &mut counts,
                    )?;
                }

                let mut stats = FlatFieldStats::zeros(num_columns, num_terms);
                let counts_stride = num_columns * num_terms;
                for row in 0..num_rows {
                    let lengths = &all_tokens[row * num_columns..(row + 1) * num_columns];
                    if lengths.iter().all(|length| *length == 0) {
                        continue;
                    }
                    let row_id = row_id_array.value(row);
                    let row_counts = &counts[row * counts_stride..(row + 1) * counts_stride];
                    stats.fold_row(row_id, &stats_masks, lengths, row_counts);
                }

                if let Some(t) = &elapsed_compute {
                    t.add_duration(start.elapsed());
                }
                DataFusionResult::Ok(stats)
            })
        })
        .buffered(get_num_compute_intensive_cpus());

    let mut tasks = std::pin::pin!(tasks);
    let mut totals = FlatFieldStats::zeros(num_columns, num_terms);
    while let Some(stats) = tasks.next().await {
        totals.merge(stats?);
    }
    Ok(totals)
}

/// Tokenize, blend, and score each flat `combined_fields` batch on the fly using a
/// precomputed [`CombinedFieldsBM25Scorer`], avoiding whole-corpus buffering.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn tokenize_blend_and_score_multi(
    input: impl Stream<Item = DataFusionResult<RecordBatch>> + Send + 'static,
    tokenizer: Box<dyn LanceTokenizer>,
    query_tokens: Arc<Tokens>,
    terms: Arc<Vec<String>>,
    doc_col_indices: Arc<Vec<usize>>,
    weights: Arc<Vec<f32>>,
    emit_mask: Option<Arc<RowAddrMask>>,
    scoring: super::super::query::CombinedFieldsScoring,
    scorer: Arc<super::super::scorer::CombinedFieldsBM25Scorer>,
    target_batch_size: usize,
    elapsed_compute: Option<Time>,
) -> SendableRecordBatchStream {
    let num_columns = doc_col_indices.len();
    let num_terms = terms.len();
    let query_token_indices = Arc::new(query_token_indices(query_tokens.as_ref()));

    let scored_batches = input
        .map(move |batch| {
            let mut tokenizer = tokenizer.box_clone();
            let query_token_indices = query_token_indices.clone();
            let terms = terms.clone();
            let doc_col_indices = doc_col_indices.clone();
            let weights = weights.clone();
            let emit_mask = emit_mask.clone();
            let scorer = scorer.clone();
            let elapsed_compute = elapsed_compute.clone();
            spawn_cpu(move || {
                let start = std::time::Instant::now();
                let batch = batch?;
                let num_rows = batch.num_rows();
                let row_id_array =
                    batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();

                let mut all_tokens = vec![0u64; num_rows * num_columns];
                let mut counts = vec![0u64; num_rows * num_columns * num_terms];
                for (column_slot, doc_col_idx) in doc_col_indices.iter().enumerate() {
                    count_column_into(
                        batch.column(*doc_col_idx),
                        num_columns,
                        num_terms,
                        column_slot,
                        &mut tokenizer,
                        &query_token_indices,
                        &mut all_tokens,
                        &mut counts,
                    )?;
                }

                let mut row_ids = UInt64Builder::new();
                let mut scores = Float32Builder::new();
                let mut term_freqs = vec![0.0f32; num_terms];
                let counts_stride = num_columns * num_terms;
                for row in 0..num_rows {
                    let row_id = row_id_array.value(row);
                    if emit_mask
                        .as_ref()
                        .is_some_and(|mask| !mask.selected(row_id))
                    {
                        continue;
                    }
                    let lengths = &all_tokens[row * num_columns..(row + 1) * num_columns];
                    if lengths.iter().all(|length| *length == 0) {
                        continue;
                    }
                    let row_counts = &counts[row * counts_stride..(row + 1) * counts_stride];

                    // Preserve exact column-slot f32 accumulation order.
                    term_freqs.fill(0.0);
                    let mut doc_length = 0f32;
                    for (column, weight) in weights.iter().enumerate() {
                        doc_length += weight * lengths[column] as f32;
                        let base = column * num_terms;
                        for (term, tf) in term_freqs.iter_mut().enumerate() {
                            *tf += weight * row_counts[base + term] as f32;
                        }
                    }
                    let matches = if scoring.operator == super::super::query::Operator::And {
                        term_freqs.iter().all(|tf| *tf > 0.0)
                    } else {
                        term_freqs.iter().any(|tf| *tf > 0.0)
                    };
                    if !matches {
                        continue;
                    }
                    let score: f32 = terms
                        .iter()
                        .zip(&term_freqs)
                        .map(|(term, tf)| {
                            scorer.query_weight(term) * scorer.doc_weight(*tf, doc_length)
                        })
                        .sum();
                    if score > 0.0 {
                        row_ids.append_value(row_id);
                        scores.append_value(scoring.scale_score(score)?);
                    }
                }

                let batch = RecordBatch::try_new(
                    FTS_SCHEMA.clone(),
                    vec![
                        Arc::new(row_ids.finish()) as ArrayRef,
                        Arc::new(scores.finish()) as ArrayRef,
                    ],
                )?;
                let slices = slice_into_batches(batch, target_batch_size);
                if let Some(t) = &elapsed_compute {
                    t.add_duration(start.elapsed());
                }
                DataFusionResult::Ok(slices)
            })
        })
        .buffered(get_num_compute_intensive_cpus())
        .flat_map(|res| match res {
            Ok(batches) => stream::iter(batches).left_stream(),
            Err(err) => stream::once(async move { Err(err) }).right_stream(),
        });

    Box::pin(RecordBatchStreamAdapter::new(
        FTS_SCHEMA.clone(),
        scored_batches,
    ))
}

/// Tokenize one column into the `(row, column_slot)`-strided slots of
/// `all_tokens` / `counts`. Mirrors [`tokenize_and_count`]'s per-type handling: a
/// list column sums over its elements and a null leaves the slots at zero.
#[allow(clippy::too_many_arguments)]
fn count_column_into(
    doc_col: &ArrayRef,
    num_columns: usize,
    num_terms: usize,
    column_slot: usize,
    tokenizer: &mut Box<dyn LanceTokenizer>,
    query_token_indices: &HashMap<String, Vec<usize>>,
    all_tokens: &mut [u64],
    counts: &mut [u64],
) -> DataFusionResult<()> {
    let discount_overlaps = tokenizer.discount_overlaps();
    let mut record = |row: usize, doc: &str| {
        let slot = row * num_columns + column_slot;
        let base = slot * num_terms;
        let mut stream = tokenizer.token_stream_for_doc(doc);
        let mut last_position = None;
        while let Some(token) = stream.next() {
            if !discount_overlaps || last_position != Some(token.position) {
                all_tokens[slot] += 1;
            }
            last_position = Some(token.position);
            if let Some(token_indices) = query_token_indices.get(&token.text) {
                for token_index in token_indices {
                    counts[base + *token_index] += 1;
                }
            }
        }
    };
    match doc_col.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            for (row, doc) in iter_str_array(doc_col.as_ref()).enumerate() {
                if let Some(doc) = doc {
                    record(row, doc);
                }
            }
        }
        // One string per row is the whole contract: a caller whose field path
        // crosses a `List` owes a column already reduced to a row's document text
        // (the planner uses `flatten_fts_document_column`), because reducing it
        // here would count the elements separately and diverge from the single row
        // document the index builder wrote.
        data_type => {
            return Err(datafusion_common::DataFusionError::Execution(format!(
                "flat combined_fields search needs one string per row per column, got {}; \
                 reduce a list-bearing field path to its row document first",
                data_type
            )));
        }
    }
    Ok(())
}

pub(super) fn query_token_indices(query_tokens: &Tokens) -> HashMap<String, Vec<usize>> {
    let mut indices = HashMap::new();
    for idx in 0..query_tokens.len() {
        indices
            .entry(query_tokens.get_token(idx).to_string())
            .or_insert_with(Vec::new)
            .push(idx);
    }
    indices
}

/// Initialize the BM25 scorer
///
/// In order to calculate BM25 scores we need to know token counts for the entire corpus.  We extract these from the
/// counted input of the flat search combined with any counts recorded for the indexed portion.
pub(super) fn initialize_scorer(
    base_scorer: Option<&MemBM25Scorer>,
    query_tokens: &Tokens,
    counted_input: &RecordBatch,
) -> MemBM25Scorer {
    let mut total_tokens = 0;
    let mut num_docs = 0;
    let mut all_token_counts = vec![0; query_tokens.len()];

    if let Some(base_scorer) = base_scorer {
        total_tokens += base_scorer.total_tokens;
        num_docs += base_scorer.num_docs;
        for (token_index, token) in query_tokens.into_iter().enumerate() {
            all_token_counts[token_index] = base_scorer.num_docs_containing_token(token) as u64;
        }
    }

    num_docs += counted_input.num_rows();
    total_tokens +=
        arrow::compute::sum(counted_input[FLAT_ALL_TOKENS_COL].as_primitive::<UInt64Type>())
            .unwrap_or_default();

    let mut input_token_counters = counted_input[FLAT_QUERY_TOKEN_COUNTS_COL]
        .as_fixed_size_list()
        .values()
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied();

    for _ in 0..counted_input.num_rows() {
        for token_count in all_token_counts.iter_mut() {
            if input_token_counters.next().unwrap_or_default() > 0 {
                *token_count += 1;
            }
        }
    }

    let token_counts_map = all_token_counts
        .into_iter()
        .enumerate()
        .map(|(token_index, count)| {
            (
                query_tokens.get_token(token_index).to_string(),
                count as usize,
            )
        })
        .collect::<HashMap<String, usize>>();
    MemBM25Scorer::new(total_tokens, num_docs, token_counts_map)
}

pub(super) fn flat_bm25_score(
    query_tokens: &Tokens,
    counted_input: &RecordBatch,
    scorer: &MemBM25Scorer,
    document_granularity: DocumentGranularity,
    operator: Operator,
    boost: f32,
    phrase_slop: Option<u32>,
) -> Result<RecordBatch> {
    let mut row_ids_builder = UInt64Builder::with_capacity(counted_input.num_rows());
    let mut scores_builder = Float32Builder::with_capacity(counted_input.num_rows());
    let coordinate_rank = document_coordinate_rank(counted_input.schema().as_ref());
    let input_doc_indices = (0..coordinate_rank)
        .map(|rank| {
            let coordinate_column = doc_index_storage_column(rank);
            counted_input
                .column_by_name(&coordinate_column)
                .ok_or_else(|| {
                    Error::internal(format!(
                        "flat ListElement FTS is missing {coordinate_column}"
                    ))
                })
                .map(|column| column.as_primitive::<UInt32Type>())
        })
        .collect::<Result<Vec<_>>>()?;
    if document_granularity.is_list_element() != (coordinate_rank > 0) {
        return Err(Error::internal(
            "flat FTS document granularity does not match its coordinate columns".to_string(),
        ));
    }
    let mut doc_indices_builder = document_granularity.is_list_element().then(|| {
        ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
            "item",
            DataType::UInt32,
            false,
        ))
    });
    let query_groups = query_position_groups(query_tokens, phrase_slop.is_some());

    let mut row_ids_iter = counted_input[fts_identity_column_of(counted_input)]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied();
    let mut all_token_counts_iter = counted_input[FLAT_ALL_TOKENS_COL]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied();
    let query_token_counts = counted_input[FLAT_QUERY_TOKEN_COUNTS_COL]
        .as_fixed_size_list()
        .values()
        .as_primitive::<UInt64Type>()
        .values();
    let query_weights = flat_bm25_query_weights(query_tokens, scorer, phrase_slop.is_some());
    let phrase_matches = phrase_slop
        .map(|_| {
            counted_input
                .column_by_name(FLAT_PHRASE_MATCH_COL)
                .ok_or_else(|| Error::internal("flat phrase FTS is missing phrase matches"))
                .and_then(|column| {
                    column
                        .as_any()
                        .downcast_ref::<BooleanArray>()
                        .ok_or_else(|| {
                            Error::internal("flat phrase matches must be a Boolean column")
                        })
                })
        })
        .transpose()?;
    for (input_index, query_token_counts) in query_token_counts
        .chunks_exact(query_tokens.len())
        .enumerate()
    {
        let num_tokens_in_doc = all_token_counts_iter.next().expect_ok()?;
        let row_id = row_ids_iter.next().expect_ok()?;
        if num_tokens_in_doc == 0 {
            continue;
        }
        if operator == Operator::And
            && !query_groups
                .iter()
                .all(|group| group.iter().any(|idx| query_token_counts[*idx] > 0))
        {
            continue;
        }
        if phrase_matches.is_some_and(|matches| !matches.value(input_index)) {
            continue;
        }
        let doc_norm = bm25_length_norm(num_tokens_in_doc as f32, scorer.avg_doc_length());
        let mut score = 0.0;
        for (weight, freq) in query_weights.iter().zip(query_token_counts) {
            score += weight * bm25_tf_factor(*freq as f32, doc_norm);
        }
        if score > 0.0 {
            row_ids_builder.append_value(row_id);
            if let Some(builder) = doc_indices_builder.as_mut() {
                for input_doc_index in &input_doc_indices {
                    builder
                        .values()
                        .append_value(input_doc_index.value(input_index));
                }
                builder.append(true);
            }
            scores_builder.append_value(score * boost);
        }
    }

    let row_ids = row_ids_builder.finish();
    let scores = scores_builder.finish();
    let mut columns = vec![Arc::new(row_ids) as ArrayRef];
    if let Some(mut builder) = doc_indices_builder {
        columns.push(Arc::new(builder.finish()) as ArrayRef);
    }
    columns.push(Arc::new(scores) as ArrayRef);
    let batch = RecordBatch::try_new(
        fts_schema(
            document_granularity,
            fts_identity_domain_of(counted_input.schema_ref()),
        ),
        columns,
    )?;
    Ok(batch)
}

/// Compute per-slot BM25 query weights for flat FTS scoring.
///
/// Weights are aligned with `query_tokens`. Because the inverted scan loads
/// each term once per logical position (`Tokens::position` for phrase queries,
/// `Tokens::term_group` otherwise), repeated `(position, token)` pairs receive
/// `0.0` after their first occurrence so flat scoring matches indexed scoring
/// without changing token count slot indices.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use lance_index::scalar::inverted::{
///     MemBM25Scorer, Scorer, flat_bm25_query_weights,
///     query::Tokens,
///     tokenizer::document_tokenizer::DocType,
/// };
///
/// let tokens = Tokens::with_positions(
///     vec!["api".into(), "api".into(), "list".into()],
///     vec![0, 0, 1],
///     DocType::Text,
/// );
/// let scorer = MemBM25Scorer::new(
///     10,
///     2,
///     HashMap::from([("api".into(), 1), ("list".into(), 2)]),
/// );
/// let weights = flat_bm25_query_weights(&tokens, &scorer, false);
/// assert_eq!(
///     weights,
///     vec![scorer.query_weight("api"), 0.0, scorer.query_weight("list")]
/// );
/// ```
pub fn flat_bm25_query_weights<S: Scorer + ?Sized>(
    query_tokens: &Tokens,
    scorer: &S,
    is_phrase_query: bool,
) -> Vec<f32> {
    let mut query_weights = query_tokens
        .into_iter()
        .map(|token| scorer.query_weight(token))
        .collect::<Vec<_>>();
    if query_tokens.has_repeated_terms() {
        // The inverted scan loads each term once per logical position. Keep
        // the flat count slots aligned while suppressing duplicate weights.
        let mut seen = HashSet::with_capacity(query_tokens.len());
        for (idx, (token, weight)) in query_tokens.into_iter().zip(&mut query_weights).enumerate() {
            let position = query_tokens.position_for_query(idx, is_phrase_query);
            if !seen.insert((position, token)) {
                *weight = 0.0;
            }
        }
    }
    query_weights
}

#[doc(hidden)]
pub fn query_position_groups(query_tokens: &Tokens, is_phrase_query: bool) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    let mut current_position = None;
    for idx in 0..query_tokens.len() {
        let position = query_tokens.position_for_query(idx, is_phrase_query);
        if is_phrase_query && current_position.is_some_and(|previous| position < previous) {
            // Some tokenizers emit phrase offsets out of order. Sort token
            // indices so each group still addresses the original token columns.
            return (0..query_tokens.len())
                .sorted_unstable_by_key(|&index| (query_tokens.position(index), index))
                .chunk_by(|&index| query_tokens.position(index))
                .into_iter()
                .map(|(_, group)| group.collect())
                .collect();
        }
        if current_position != Some(position) {
            current_position = Some(position);
            groups.push(Vec::new());
        }
        groups
            .last_mut()
            .expect("a group should exist after pushing for position")
            .push(idx);
    }
    groups
}

#[deprecated(
    note = "use `flat_bm25_search_stream_with_metrics` to record CPU compute \
            time on a metric handle; pass `None` for the old behavior"
)]
pub async fn flat_bm25_search_stream(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    tokenizer: Box<dyn LanceTokenizer>,
    base_scorer: Option<MemBM25Scorer>,
    target_batch_size: usize,
) -> DataFusionResult<SendableRecordBatchStream> {
    flat_bm25_search_stream_with_metrics(
        input,
        doc_col,
        query,
        tokenizer,
        base_scorer,
        target_batch_size,
        None,
    )
    .await
}

/// Same as [`flat_bm25_search_stream`] but accepts an optional `Time` handle
/// that, if provided, will receive the CPU time spent in (a) per-batch
/// tokenization on the `spawn_cpu` worker threads and (b) the synchronous
/// scoring phase. This lets a calling `ExecutionPlan` report accurate
/// `elapsed_compute` without double-counting upstream poll time.
pub async fn flat_bm25_search_stream_with_metrics(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    tokenizer: Box<dyn LanceTokenizer>,
    base_scorer: Option<MemBM25Scorer>,
    target_batch_size: usize,
    elapsed_compute: Option<Time>,
) -> DataFusionResult<SendableRecordBatchStream> {
    flat_bm25_search_stream_with_metrics_and_operator(
        input,
        doc_col,
        query,
        tokenizer,
        base_scorer,
        target_batch_size,
        Operator::Or,
        elapsed_compute,
    )
    .await
}

/// Same as [`flat_bm25_search_stream_with_metrics`] but applies the provided
/// match operator when deciding whether a flat-scanned row is a hit.
///
/// # Examples
///
/// ```no_run
/// # async fn example(
/// #     input: datafusion_execution::SendableRecordBatchStream,
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// use lance_index::scalar::inverted::{
///     flat_bm25_search_stream_with_metrics_and_operator, query::Operator, InvertedIndexParams,
/// };
///
/// let tokenizer = InvertedIndexParams::code().build()?;
/// let _stream = flat_bm25_search_stream_with_metrics_and_operator(
///     input,
///     "code".to_string(),
///     "Result".to_string(),
///     tokenizer,
///     None,
///     1024,
///     Operator::And,
///     None,
/// )
/// .await?;
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)]
pub async fn flat_bm25_search_stream_with_metrics_and_operator(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    tokenizer: Box<dyn LanceTokenizer>,
    base_scorer: Option<MemBM25Scorer>,
    target_batch_size: usize,
    operator: Operator,
    elapsed_compute: Option<Time>,
) -> DataFusionResult<SendableRecordBatchStream> {
    Ok(flat_bm25_search_stream_with_options_and_scorer(
        input,
        doc_col,
        query,
        tokenizer,
        base_scorer,
        FlatBm25SearchOptions {
            target_batch_size,
            elapsed_compute,
            document_granularity: DocumentGranularity::Row,
            operator,
            boost: 1.0,
            phrase_slop: None,
        },
    )
    .await?
    .0)
}

/// Options for flat BM25 search execution.
pub struct FlatBm25SearchOptions {
    /// Maximum output record batch size.
    pub target_batch_size: usize,
    /// Optional DataFusion metric tracking compute time.
    pub elapsed_compute: Option<Time>,
    /// Logical FTS document boundary.
    pub document_granularity: DocumentGranularity,
    /// Match operator applied within each logical document.
    pub operator: Operator,
    /// Score multiplier for the match query.
    pub boost: f32,
    /// Phrase slop. When set, documents must contain the query tokens in order.
    pub phrase_slop: Option<u32>,
}

/// Fuzzy matching options for [`flat_bm25_search_stream_with_fuzzy_and_scorer`].
#[derive(Debug, Clone)]
pub struct FlatBm25FuzzyOptions {
    /// Edit distance (`Some(0)` exact, `Some(d > 0)` explicit fuzzy, `None` AUTO).
    pub fuzziness: Option<u32>,
    /// Maximum total expanded terms across all query groups.
    pub max_expansions: usize,
    /// Exact prefix length that must match before fuzzy edits apply.
    pub prefix_length: u32,
    /// Match the last query position as a prefix of document terms.
    pub last_as_prefix: bool,
    /// Optional canonical pre-expanded vocabulary and corpus-wide BM25 scorer.
    /// When set, skips flat vocabulary discovery and scores directly against
    /// `prepared_query`.
    pub prepared_query: Option<Arc<PreparedBm25Query>>,
}

impl Default for FlatBm25FuzzyOptions {
    fn default() -> Self {
        Self {
            fuzziness: Some(0),
            max_expansions: 50,
            prefix_length: 0,
            last_as_prefix: false,
            prepared_query: None,
        }
    }
}

struct FuzzyMatchedDoc {
    row_id: u64,
    doc_indices: Vec<u32>,
    all_tokens: u64,
    term_freqs: Vec<(String, u64)>,
}

struct FuzzyBatchAccum {
    doc_count: usize,
    total_tokens: u64,
    term_df: HashMap<String, usize>,
    candidates_by_group: Vec<BTreeSet<String>>,
    matched_docs: Vec<FuzzyMatchedDoc>,
}

/// Run a flat BM25 search supporting exact matching, bounded fuzzy matching
/// (with identical `FuzzyAutomaton`, `auto_fuzziness`, `prefix_length`, and
/// `max_expansions` semantics to indexed search), and canonical
/// [`PreparedBm25Query`] replay.
#[allow(clippy::too_many_arguments)]
pub async fn flat_bm25_search_stream_with_fuzzy_and_scorer(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    doc_tokenizer: Box<dyn LanceTokenizer>,
    query_tokenizer: Box<dyn LanceTokenizer>,
    indexed_segments: &[Arc<InvertedIndex>],
    base_scorer: Option<MemBM25Scorer>,
    options: FlatBm25SearchOptions,
    fuzzy: FlatBm25FuzzyOptions,
) -> DataFusionResult<(
    SendableRecordBatchStream,
    MemBM25Scorer,
    Option<Arc<PreparedBm25Query>>,
)> {
    flat_bm25_search_stream_with_fuzzy_scorer_and_emit_mask(
        input,
        doc_col,
        query,
        doc_tokenizer,
        query_tokenizer,
        indexed_segments,
        base_scorer,
        options,
        fuzzy,
        None,
    )
    .await
}

/// Workspace-internal entry point for [`flat_bm25_search_stream_with_fuzzy_and_scorer`]
/// that also accepts an optional `emit_mask`.
///
/// Every live row in `input` still contributes to corpus-wide BM25 statistics
/// and fuzzy vocabulary expansion, while only rows selected by `emit_mask`
/// are retained in memory and emitted for scoring.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn flat_bm25_search_stream_with_fuzzy_scorer_and_emit_mask(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    doc_tokenizer: Box<dyn LanceTokenizer>,
    mut query_tokenizer: Box<dyn LanceTokenizer>,
    indexed_segments: &[Arc<InvertedIndex>],
    base_scorer: Option<MemBM25Scorer>,
    options: FlatBm25SearchOptions,
    fuzzy: FlatBm25FuzzyOptions,
    emit_mask: Option<Arc<RowAddrMask>>,
) -> DataFusionResult<(
    SendableRecordBatchStream,
    MemBM25Scorer,
    Option<Arc<PreparedBm25Query>>,
)> {
    // This side scores the rows it was handed, so it emits the identity they
    // carry; the indexed sibling it is unioned with agrees by construction.
    let input_domain = fts_identity_domain_of(input.schema().as_ref());
    // 1. Canonical prepared-query replay (exact or fuzzy, e.g. distributed flat).
    if let Some(prepared) = fuzzy.prepared_query {
        if prepared.is_admitted() {
            return Err(datafusion_common::DataFusionError::External(Box::new(
                lance_core::Error::invalid_input(
                    "an admitted prepared FTS scorer requires the same admitted index reader",
                ),
            )));
        }
        let FlatBm25SearchOptions {
            target_batch_size,
            elapsed_compute,
            document_granularity,
            operator,
            boost,
            phrase_slop,
        } = options;
        let output_schema = fts_schema(document_granularity, input_domain);
        let prepared_scorer = prepared.scorer().as_ref().clone();
        if prepared.tokens().is_empty()
            || (operator == Operator::And && !prepared.has_all_query_positions())
        {
            return Ok((
                Box::pin(RecordBatchStreamAdapter::new(
                    output_schema,
                    stream::empty::<DataFusionResult<RecordBatch>>(),
                )),
                prepared_scorer,
                Some(prepared),
            ));
        }

        let input_schema = input.schema();
        let doc_col_idx = input_schema.index_of(&doc_col)?;
        let coordinate_rank = document_coordinate_rank(input_schema.as_ref());
        if document_granularity.is_list_element() != (coordinate_rank > 0) {
            return Err(datafusion_common::DataFusionError::Execution(
                "flat FTS document granularity does not match its input coordinate columns"
                    .to_string(),
            ));
        }
        let input = if let Some(emit_mask) = emit_mask {
            let filter_schema = input_schema.clone();
            let filter_elapsed = elapsed_compute.clone();
            let filtered = input.try_filter_map(move |batch| {
                let emit_mask = emit_mask.clone();
                let filter_elapsed = filter_elapsed.clone();
                async move {
                    let start = std::time::Instant::now();
                    let out = if batch.num_rows() == 0 {
                        None
                    } else {
                        let row_ids =
                            batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();
                        let keep = BooleanArray::from_iter(
                            row_ids
                                .values()
                                .iter()
                                .map(|row_id| emit_mask.selected(*row_id)),
                        );
                        let true_count = keep.true_count();
                        if true_count == 0 {
                            None
                        } else if true_count == batch.num_rows() {
                            Some(batch)
                        } else {
                            Some(arrow::compute::filter_record_batch(&batch, &keep)?)
                        }
                    };
                    if let Some(t) = &filter_elapsed {
                        t.add_duration(start.elapsed());
                    }
                    Ok::<_, datafusion_common::DataFusionError>(out)
                }
            });
            Box::pin(RecordBatchStreamAdapter::new(filter_schema, filtered))
                as SendableRecordBatchStream
        } else {
            input
        };
        const ACCUMULATE_BYTES: usize = 256 * 1024;
        const SLICE_BYTES: usize = 512 * 1024;
        let chunked = lance_arrow::stream::rechunk_stream_by_size(
            input,
            input_schema,
            ACCUMULATE_BYTES,
            SLICE_BYTES,
        );
        let query_tokens = prepared.tokens().clone();
        let counted_input = tokenize_and_count(
            chunked,
            doc_tokenizer,
            query_tokens.clone(),
            doc_col_idx,
            elapsed_compute.clone(),
            coordinate_rank,
            phrase_slop,
        );
        let stream_scorer = prepared_scorer.clone();
        let batches = counted_input
            .map(move |batch_res| {
                let start = std::time::Instant::now();
                let result = batch_res.and_then(|batch| {
                    flat_bm25_score(
                        &query_tokens,
                        &batch,
                        &stream_scorer,
                        document_granularity,
                        operator,
                        boost,
                        phrase_slop,
                    )
                    .map(|scores| stream::iter(slice_into_batches(scores, target_batch_size)))
                    .map_err(datafusion_common::DataFusionError::from)
                });
                if let Some(t) = &elapsed_compute {
                    t.add_duration(start.elapsed());
                }
                result
            })
            .try_flatten();
        return Ok((
            Box::pin(RecordBatchStreamAdapter::new(output_schema, batches)),
            prepared_scorer,
            Some(prepared),
        ));
    }

    // 2. Exact flat search: delegate straight to the existing fast path.
    if !uses_fuzzy_expansion(fuzzy.fuzziness) && !fuzzy.last_as_prefix {
        let (stream, scorer) = flat_bm25_search_stream_with_options_scorer_and_emit_mask(
            input,
            doc_col,
            query,
            doc_tokenizer,
            base_scorer,
            options,
            emit_mask,
        )
        .await?;
        return Ok((stream, scorer, None));
    }

    // 3. Genuine fuzzy flat search over unindexed rows (+ optional indexed segments).
    let FlatBm25SearchOptions {
        target_batch_size,
        elapsed_compute,
        document_granularity,
        operator,
        boost,
        phrase_slop,
    } = options;
    let output_schema = fts_schema(document_granularity, input_domain);
    let pre_await_start = std::time::Instant::now();
    let source_tokens = try_collect_query_tokens(&query, &mut query_tokenizer)?;
    if source_tokens.is_empty() || fuzzy.max_expansions == 0 {
        let scorer = base_scorer.unwrap_or_else(|| MemBM25Scorer::new(0, 0, HashMap::new()));
        let empty_tokens = Tokens::try_from_parts(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            source_tokens.token_type().clone(),
        )?;
        let prepared = Arc::new(PreparedBm25Query::from_parts(
            Arc::new(empty_tokens),
            Arc::new(scorer.clone()),
            source_tokens.is_empty(),
        ));
        return Ok((
            Box::pin(RecordBatchStreamAdapter::new(
                output_schema,
                stream::empty::<DataFusionResult<RecordBatch>>(),
            )),
            scorer,
            Some(prepared),
        ));
    }

    let fuzzy_params = FtsSearchParams::new()
        .with_fuzziness(fuzzy.fuzziness)
        .with_max_expansions(fuzzy.max_expansions)
        .with_prefix_length(fuzzy.prefix_length)
        .with_last_as_prefix(fuzzy.last_as_prefix)
        .with_phrase_slop(phrase_slop);
    let mut grouped = BTreeMap::<u32, BTreeSet<&str>>::new();
    for idx in 0..source_tokens.len() {
        let group = source_tokens.position_for_query(idx, phrase_slop.is_some());
        grouped
            .entry(group)
            .or_default()
            .insert(source_tokens.get_token(idx));
    }
    let prefix_group = prefix_query_group(&source_tokens, &fuzzy_params);
    let mut group_automatons = Vec::with_capacity(grouped.len());
    for (group, terms) in &grouped {
        let mut automatons = Vec::with_capacity(terms.len());
        for term in terms {
            automatons.push(FuzzyAutomaton::new(
                term,
                source_tokens.token_type(),
                &fuzzy_params,
                prefix_group == Some(*group),
            )?);
        }
        group_automatons.push(automatons);
    }
    let group_automatons = Arc::new(group_automatons);
    let group_ids: Vec<_> = grouped.into_keys().collect();
    let num_groups = group_ids.len();

    let input_schema = input.schema();
    let doc_col_idx = input_schema.index_of(&doc_col)?;
    let coordinate_rank = document_coordinate_rank(input_schema.as_ref());
    if document_granularity.is_list_element() != (coordinate_rank > 0) {
        return Err(datafusion_common::DataFusionError::Execution(
            "flat FTS document granularity does not match its input coordinate columns".to_string(),
        ));
    }

    const ACCUMULATE_BYTES: usize = 256 * 1024;
    const SLICE_BYTES: usize = 512 * 1024;
    let chunked = lance_arrow::stream::rechunk_stream_by_size(
        input,
        input_schema,
        ACCUMULATE_BYTES,
        SLICE_BYTES,
    );
    if let Some(t) = &elapsed_compute {
        t.add_duration(pre_await_start.elapsed());
    }

    let discount_overlaps = doc_tokenizer.discount_overlaps();
    let mut tasks = Box::pin(
        chunked
            .map(move |batch| {
                let mut tokenizer = doc_tokenizer.box_clone();
                let group_automatons = group_automatons.clone();
                let emit_mask = emit_mask.clone();
                let elapsed_compute = elapsed_compute.clone();
                spawn_cpu(move || {
                    let start = std::time::Instant::now();
                    let batch = batch?;
                    let row_id_array =
                        batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>();
                    let input_doc_indices = (0..coordinate_rank)
                        .map(|rank| {
                            let column_name = doc_index_storage_column(rank);
                            batch
                                .column_by_name(&column_name)
                                .ok_or_else(|| {
                                    datafusion_common::DataFusionError::Internal(format!(
                                        "flat ListElement FTS is missing {column_name}"
                                    ))
                                })
                                .map(|column| column.as_primitive::<UInt32Type>())
                        })
                        .collect::<DataFusionResult<Vec<_>>>()?;

                    let mut accum = FuzzyBatchAccum {
                        doc_count: 0,
                        total_tokens: 0,
                        term_df: HashMap::new(),
                        candidates_by_group: vec![BTreeSet::new(); num_groups],
                        matched_docs: Vec::new(),
                    };
                    // Per-batch memoization: each distinct token string is checked
                    // against the fuzzy automatons at most once per batch.
                    let mut token_match_cache = HashMap::<String, Vec<usize>>::new();
                    let mut doc_term_freqs = HashMap::<String, u64>::new();

                    let mut scan_text = |doc: &str,
                                         doc_term_freqs: &mut HashMap<String, u64>,
                                         candidates_by_group: &mut [BTreeSet<String>]|
                     -> u64 {
                        let mut stream = tokenizer.token_stream_for_doc(doc);
                        let mut all_tokens = 0u64;
                        let mut last_position = None;
                        while let Some(token) = stream.next() {
                            if !discount_overlaps || last_position != Some(token.position) {
                                all_tokens += 1;
                            }
                            last_position = Some(token.position);
                            let matched_groups =
                                if let Some(cached) = token_match_cache.get(&token.text) {
                                    cached.as_slice()
                                } else {
                                    let mut matched = Vec::new();
                                    for (g_idx, automatons) in group_automatons.iter().enumerate() {
                                        if automatons.iter().any(|a| a.matches_str(&token.text)) {
                                            matched.push(g_idx);
                                        }
                                    }
                                    token_match_cache.insert(token.text.clone(), matched);
                                    token_match_cache[&token.text].as_slice()
                                };
                            if !matched_groups.is_empty() {
                                for &g_idx in matched_groups {
                                    candidates_by_group[g_idx].insert(token.text.clone());
                                }
                                *doc_term_freqs.entry(token.text.clone()).or_insert(0) += 1;
                            }
                        }
                        all_tokens
                    };

                    let finish_doc =
                        |row_index: usize,
                         row_id: u64,
                         all_tokens: u64,
                         doc_term_freqs: &mut HashMap<String, u64>,
                         accum: &mut FuzzyBatchAccum| {
                            if coordinate_rank > 0 || all_tokens > 0 {
                                accum.doc_count += 1;
                                accum.total_tokens += all_tokens;
                                if !doc_term_freqs.is_empty() {
                                    let retain_doc =
                                        emit_mask.as_ref().is_none_or(|mask| mask.selected(row_id));
                                    let mut term_freqs = if retain_doc {
                                        Vec::with_capacity(doc_term_freqs.len())
                                    } else {
                                        Vec::new()
                                    };
                                    for (term, freq) in doc_term_freqs.drain() {
                                        *accum.term_df.entry(term.clone()).or_insert(0) += 1;
                                        if retain_doc {
                                            term_freqs.push((term, freq));
                                        }
                                    }
                                    if retain_doc {
                                        // Fix the f32 accumulation order so hash iteration cannot
                                        // change scores between identical documents or searches.
                                        term_freqs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                                        let doc_indices = input_doc_indices
                                            .iter()
                                            .map(|col| col.value(row_index))
                                            .collect();
                                        accum.matched_docs.push(FuzzyMatchedDoc {
                                            row_id,
                                            doc_indices,
                                            all_tokens,
                                            term_freqs,
                                        });
                                    }
                                }
                            } else {
                                doc_term_freqs.clear();
                            }
                        };

                    match batch.column(doc_col_idx).data_type() {
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                            for (row_index, (doc, row_id)) in
                                iter_str_array(batch.column(doc_col_idx))
                                    .zip(row_id_array.values().iter())
                                    .enumerate()
                            {
                                doc_term_freqs.clear();
                                let all_tokens = match doc {
                                    Some(doc) => scan_text(
                                        doc,
                                        &mut doc_term_freqs,
                                        &mut accum.candidates_by_group,
                                    ),
                                    None => 0,
                                };
                                finish_doc(
                                    row_index,
                                    *row_id,
                                    all_tokens,
                                    &mut doc_term_freqs,
                                    &mut accum,
                                );
                            }
                        }
                        DataType::List(_) => {
                            if coordinate_rank != 0 {
                                return Err(datafusion_common::DataFusionError::Internal(
                                "ListElement flat FTS input must be expanded to string documents"
                                    .to_string(),
                            ));
                            }
                            let doc_array = batch.column(doc_col_idx).as_list::<i32>();
                            for i in 0..row_id_array.len() {
                                doc_term_freqs.clear();
                                let mut all_tokens = 0u64;
                                if !doc_array.is_null(i) {
                                    let elements = doc_array.value(i);
                                    for element in iter_str_array(elements.as_ref()).flatten() {
                                        all_tokens += scan_text(
                                            element,
                                            &mut doc_term_freqs,
                                            &mut accum.candidates_by_group,
                                        );
                                    }
                                }
                                finish_doc(
                                    i,
                                    row_id_array.value(i),
                                    all_tokens,
                                    &mut doc_term_freqs,
                                    &mut accum,
                                );
                            }
                        }
                        DataType::LargeList(_) => {
                            if coordinate_rank != 0 {
                                return Err(datafusion_common::DataFusionError::Internal(
                                "ListElement flat FTS input must be expanded to string documents"
                                    .to_string(),
                            ));
                            }
                            let doc_array = batch.column(doc_col_idx).as_list::<i64>();
                            for i in 0..row_id_array.len() {
                                doc_term_freqs.clear();
                                let mut all_tokens = 0u64;
                                if !doc_array.is_null(i) {
                                    let elements = doc_array.value(i);
                                    for element in iter_str_array(elements.as_ref()).flatten() {
                                        all_tokens += scan_text(
                                            element,
                                            &mut doc_term_freqs,
                                            &mut accum.candidates_by_group,
                                        );
                                    }
                                }
                                finish_doc(
                                    i,
                                    row_id_array.value(i),
                                    all_tokens,
                                    &mut doc_term_freqs,
                                    &mut accum,
                                );
                            }
                        }
                        data_type => {
                            return Err(datafusion_common::DataFusionError::Execution(format!(
                                "unsupported data type {} for flat full text search",
                                data_type
                            )));
                        }
                    }
                    if let Some(t) = &elapsed_compute {
                        t.add_duration(start.elapsed());
                    }
                    DataFusionResult::Ok(accum)
                })
            })
            .buffered(get_num_compute_intensive_cpus()),
    );

    let mut flat_doc_count = 0usize;
    let mut flat_total_tokens = 0u64;
    let mut flat_df = HashMap::<String, usize>::new();
    let mut candidates_by_group = vec![BTreeSet::<String>::new(); num_groups];
    let mut matched_docs = Vec::new();
    while let Some(batch_accum) = tasks.try_next().await? {
        flat_doc_count += batch_accum.doc_count;
        flat_total_tokens += batch_accum.total_tokens;
        for (term, df) in batch_accum.term_df {
            *flat_df.entry(term).or_insert(0) += df;
        }
        for (g_idx, group_set) in batch_accum.candidates_by_group.into_iter().enumerate() {
            candidates_by_group[g_idx].extend(group_set);
        }
        matched_docs.extend(batch_accum.matched_docs);
    }

    let flat_groups = group_ids.into_iter().zip(candidates_by_group).collect();
    let prepared_tokens = expand_fuzzy_vocabulary(
        indexed_segments.iter().map(Arc::as_ref),
        &source_tokens,
        &fuzzy_params,
        operator,
        Some(&flat_groups),
    )?;
    let surviving_groups: HashSet<_> = (0..prepared_tokens.len())
        .map(|idx| prepared_tokens.term_group(idx))
        .collect();
    let has_all_query_positions = surviving_groups.len() == num_groups;

    let unique_expanded: Vec<String> = (&prepared_tokens)
        .into_iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut total_docs = flat_doc_count;
    let mut total_tokens = flat_total_tokens;
    let mut token_docs: HashMap<String, usize> = unique_expanded
        .iter()
        .map(|term| (term.clone(), flat_df.get(term).copied().unwrap_or(0)))
        .collect();
    if !indexed_segments.is_empty() && base_scorer.is_none() {
        let io_parallelism = indexed_segments
            .iter()
            .map(|segment| {
                segment
                    .store_ref()
                    .map_or(1, |store| store.io_parallelism())
                    .max(1)
            })
            .min()
            .unwrap_or(1)
            .min(tokio::sync::Semaphore::MAX_PERMITS);
        let permits = Arc::new(tokio::sync::Semaphore::new(io_parallelism));
        let mut segment_stats = stream::iter(indexed_segments.iter().cloned().map(|segment| {
            let permits = Arc::clone(&permits);
            let terms = &unique_expanded;
            async move {
                segment
                    .bm25_stats_for_terms_with_permits(terms, None, Some(permits))
                    .await
            }
        }))
        .buffered(io_parallelism);
        while let Some((seg_tokens, seg_docs, seg_df)) = segment_stats.try_next().await? {
            total_docs += seg_docs;
            total_tokens += seg_tokens;
            for (term, df) in unique_expanded.iter().zip(seg_df) {
                *token_docs.entry(term.clone()).or_insert(0) += df;
            }
        }
    } else if let Some(base) = base_scorer {
        total_docs += base.num_docs;
        total_tokens += base.total_tokens;
        for term in &unique_expanded {
            *token_docs.entry(term.clone()).or_insert(0) += base.num_docs_containing_token(term);
        }
    }
    let final_scorer = MemBM25Scorer::new(total_tokens, total_docs, token_docs);
    let prepared_query = Arc::new(PreparedBm25Query::from_parts(
        Arc::new(prepared_tokens),
        Arc::new(final_scorer.clone()),
        has_all_query_positions,
    ));

    let expanded_tokens = prepared_query.tokens().as_ref();
    if expanded_tokens.is_empty()
        || (operator == Operator::And && !has_all_query_positions)
        || matched_docs.is_empty()
    {
        return Ok((
            Box::pin(RecordBatchStreamAdapter::new(
                output_schema,
                stream::empty::<DataFusionResult<RecordBatch>>(),
            )),
            final_scorer,
            Some(prepared_query),
        ));
    }

    // Score retained documents against ONLY the surviving expanded tokens.
    let mut term_to_expanded_indices = HashMap::<&str, Vec<usize>>::new();
    for (idx, token) in expanded_tokens.into_iter().enumerate() {
        term_to_expanded_indices
            .entry(token.as_str())
            .or_default()
            .push(idx);
    }
    let query_weights =
        flat_bm25_query_weights(expanded_tokens, &final_scorer, phrase_slop.is_some());
    let distinct_group_count = surviving_groups.len();
    let avg_dl = final_scorer.avg_doc_length();

    let mut row_ids_builder = UInt64Builder::with_capacity(matched_docs.len());
    let mut scores_builder = Float32Builder::with_capacity(matched_docs.len());
    let mut doc_indices_builder = document_granularity.is_list_element().then(|| {
        ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
            "item",
            DataType::UInt32,
            false,
        ))
    });
    let mut matched_groups_set = HashSet::with_capacity(distinct_group_count);

    for doc in &matched_docs {
        if doc.all_tokens == 0 {
            continue;
        }
        let doc_norm = bm25_length_norm(doc.all_tokens as f32, avg_dl);
        let mut score = 0.0f32;
        let mut any_match = false;
        matched_groups_set.clear();
        for (term, freq) in &doc.term_freqs {
            if let Some(indices) = term_to_expanded_indices.get(term.as_str()) {
                any_match = true;
                let tf_factor = bm25_tf_factor(*freq as f32, doc_norm);
                for &idx in indices {
                    score += query_weights[idx] * tf_factor;
                    if operator == Operator::And {
                        matched_groups_set.insert(expanded_tokens.term_group(idx));
                    }
                }
            }
        }
        if !any_match {
            continue;
        }
        if operator == Operator::And && matched_groups_set.len() < distinct_group_count {
            continue;
        }
        if score > 0.0 {
            row_ids_builder.append_value(doc.row_id);
            if let Some(builder) = doc_indices_builder.as_mut() {
                for &coord in &doc.doc_indices {
                    builder.values().append_value(coord);
                }
                builder.append(true);
            }
            scores_builder.append_value(score * boost);
        }
    }

    let mut columns = vec![Arc::new(row_ids_builder.finish()) as ArrayRef];
    if let Some(mut builder) = doc_indices_builder {
        columns.push(Arc::new(builder.finish()) as ArrayRef);
    }
    columns.push(Arc::new(scores_builder.finish()) as ArrayRef);
    let batch = RecordBatch::try_new(output_schema.clone(), columns)?;
    let out_batches = if batch.num_rows() == 0 {
        Vec::new()
    } else {
        slice_into_batches(batch, target_batch_size)
    };
    Ok((
        Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream::iter(out_batches),
        )),
        final_scorer,
        Some(prepared_query),
    ))
}

/// Run a flat BM25 search and return the scorer initialized from both the
/// optional indexed corpus and the flat input corpus.
pub async fn flat_bm25_search_stream_with_options_and_scorer(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    tokenizer: Box<dyn LanceTokenizer>,
    base_scorer: Option<MemBM25Scorer>,
    options: FlatBm25SearchOptions,
) -> DataFusionResult<(SendableRecordBatchStream, MemBM25Scorer)> {
    flat_bm25_search_stream_with_options_scorer_and_emit_mask(
        input,
        doc_col,
        query,
        tokenizer,
        base_scorer,
        options,
        None,
    )
    .await
}

async fn flat_bm25_search_stream_with_options_scorer_and_emit_mask(
    input: SendableRecordBatchStream,
    doc_col: String,
    query: String,
    tokenizer: Box<dyn LanceTokenizer>,
    base_scorer: Option<MemBM25Scorer>,
    options: FlatBm25SearchOptions,
    emit_mask: Option<Arc<RowAddrMask>>,
) -> DataFusionResult<(SendableRecordBatchStream, MemBM25Scorer)> {
    let FlatBm25SearchOptions {
        target_batch_size,
        elapsed_compute,
        document_granularity,
        operator,
        boost,
        phrase_slop,
    } = options;
    let mut tokenizer = tokenizer;
    // This side scores the rows it was handed, so it emits the identity they
    // carry; the indexed sibling it is unioned with agrees by construction.
    let input_domain = fts_identity_domain_of(input.schema().as_ref());
    let output_schema = fts_schema(document_granularity, input_domain);

    // Pre-await synchronous work: query tokenization + chunk-stream setup.
    let pre_await_start = std::time::Instant::now();
    let query_tokens = Arc::new(try_collect_query_tokens(&query, &mut tokenizer)?);

    // A query that tokenizes to no terms (e.g. only stop words) has no
    // searchable content and matches nothing. Return early rather than
    // proceeding. This mirrors the indexed search path, which already
    // short-circuits on empty query tokens.
    if query_tokens.is_empty() {
        let scorer = base_scorer.unwrap_or_else(|| MemBM25Scorer::new(0, 0, HashMap::new()));
        return Ok((
            Box::pin(RecordBatchStreamAdapter::new(
                output_schema,
                stream::empty::<DataFusionResult<RecordBatch>>(),
            )),
            scorer,
        ));
    }

    let input_schema = input.schema();
    let doc_col_idx = input_schema.index_of(&doc_col)?;
    let coordinate_rank = document_coordinate_rank(input_schema.as_ref());
    if document_granularity.is_list_element() != (coordinate_rank > 0) {
        return Err(datafusion_common::DataFusionError::Execution(
            "flat FTS document granularity does not match its input coordinate columns".to_string(),
        ));
    }

    // Accumulate small batches until this threshold before dispatching a task.
    const ACCUMULATE_BYTES: usize = 256 * 1024;
    // Slice oversized batches down to roughly this size.
    const SLICE_BYTES: usize = 512 * 1024;

    // Phase 1 - rechunk the input stream into appropriately sized chunks.  Tokenization is
    // fairly CPU-intensive, and we don't need too much data to justify a new thread task.
    let chunked = lance_arrow::stream::rechunk_stream_by_size(
        input,
        input_schema,
        ACCUMULATE_BYTES,
        SLICE_BYTES,
    );
    if let Some(t) = &elapsed_compute {
        t.add_duration(pre_await_start.elapsed());
    }

    // Phase 2 - For each row we need to know the total number of tokens and the count of each
    // of the query tokens.  For example, if the query is "book" and the row is "the book shop"
    // and we are tokenizing with a whitespace tokenizer, we need to know that there are 3 tokens
    // and the token book appears once.
    let mut counted_input = tokenize_and_count(
        chunked,
        tokenizer,
        query_tokens.clone(),
        doc_col_idx,
        elapsed_compute.clone(),
        coordinate_rank,
        phrase_slop,
    );
    let mut scorer = initialize_scorer(
        base_scorer.as_ref(),
        &query_tokens,
        &RecordBatch::new_empty(counted_input.schema()),
    );
    let mut matching_batches = Vec::new();
    let query_groups = query_position_groups(&query_tokens, phrase_slop.is_some());
    let mut retained_bytes = 0;
    let mut warned = false;
    while let Some(batch) = counted_input.try_next().await? {
        let start = std::time::Instant::now();
        // Nonmatching documents still contribute to the corpus length and term
        // frequencies. Discard their per-document counts only after this update.
        scorer = initialize_scorer(Some(&scorer), &query_tokens, &batch);
        let counts = batch
            .column_by_name(FLAT_QUERY_TOKEN_COUNTS_COL)
            .ok_or_else(|| Error::internal("flat FTS counts are missing query token counts"))?
            .as_fixed_size_list()
            .values()
            .as_primitive::<UInt64Type>();
        let phrase_matches = phrase_slop
            .map(|_| {
                batch
                    .column_by_name(FLAT_PHRASE_MATCH_COL)
                    .ok_or_else(|| Error::internal("flat phrase FTS is missing phrase matches"))
                    .map(|column| column.as_boolean())
            })
            .transpose()?;
        let row_ids = emit_mask
            .as_ref()
            .map(|_| batch[fts_identity_column_of(&batch)].as_primitive::<UInt64Type>());
        let matches = BooleanArray::from_iter(
            counts
                .values()
                .chunks_exact(query_tokens.len())
                .enumerate()
                .map(|(row, counts)| {
                    emit_mask
                        .as_ref()
                        .zip(row_ids)
                        .is_none_or(|(mask, ids)| mask.selected(ids.value(row)))
                        && counts.iter().any(|count| *count > 0)
                        && (operator != Operator::And
                            || query_groups
                                .iter()
                                .all(|group| group.iter().any(|idx| counts[*idx] > 0)))
                        && phrase_matches.is_none_or(|matches| matches.value(row))
                }),
        );
        if matches.true_count() > 0 {
            let batch = arrow::compute::filter_record_batch(&batch, &matches)?;
            retained_bytes += batch.get_array_memory_size() as u64;
            if retained_bytes > BYTES_ACCUMULATED_WARNING_THRESHOLD && !warned {
                tracing::warn!(
                    "Flat full text search is retaining a large number of matching token counts. Consider using an FTS index instead."
                );
                warned = true;
            }
            matching_batches.push(batch);
        }
        if let Some(t) = &elapsed_compute {
            t.add_duration(start.elapsed());
        }
    }

    // Statistics must be complete before either the indexed or flat arm scores.
    // Score on demand, releasing each count batch as downstream top-k consumes it.
    let stream_scorer = scorer.clone();
    let batches = stream::iter(matching_batches)
        .map(move |batch| {
            let start = std::time::Instant::now();
            let result = flat_bm25_score(
                &query_tokens,
                &batch,
                &stream_scorer,
                document_granularity,
                operator,
                boost,
                phrase_slop,
            )
            .map(|scores| stream::iter(slice_into_batches(scores, target_batch_size)))
            .map_err(datafusion_common::DataFusionError::from);
            if let Some(t) = &elapsed_compute {
                t.add_duration(start.elapsed());
            }
            result
        })
        .try_flatten();
    Ok((
        Box::pin(RecordBatchStreamAdapter::new(output_schema, batches)),
        scorer,
    ))
}

/// Cut one scored batch into the `target_batch_size` chunks a flat FTS scan
/// emits. Slicing is zero-copy, so the input batch's scores share one allocation.
pub(in super::super) fn slice_into_batches(
    batch: RecordBatch,
    target_batch_size: usize,
) -> Vec<DataFusionResult<RecordBatch>> {
    let num_out_batches = batch.num_rows().div_ceil(target_batch_size);
    let mut batches = Vec::with_capacity(num_out_batches);
    for i in 0..num_out_batches {
        let start = i * target_batch_size;
        let len = (batch.num_rows() - start).min(target_batch_size);
        batches.push(Ok(batch.slice(start, len)));
    }
    batches
}

pub fn is_phrase_query(query: &str) -> bool {
    phrase_query_text(query).is_some()
}

pub(super) fn phrase_query_text(query: &str) -> Option<&str> {
    query.strip_prefix('\"')?.strip_suffix('\"')
}
