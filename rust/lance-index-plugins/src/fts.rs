// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use futures::future::try_join_all;
use lance_core::cache::LanceCache;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, FtsQuery, FtsSearchParams, MatchQuery, MultiMatchQuery, Operator,
    Tokens, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, INVERTED_INDEX_VERSION_V2, INVERTED_INDEX_VERSION_V3, InvertedIndex,
    InvertedIndexPlugin, MemBM25Scorer, build_global_bm25_scorer, compound_search_with_base_scorer,
    cross_column_compound_search_with_base_scorers, prepare_bm25_query_with_operator,
};
use lance_index_api::{
    BatchStream, BuildIndex, BuildJob, Call, ColumnSegment, Error, Finished, Hints,
    IndexDescriptor, IndexPlugin, IndexSegment, IndexStorage, Literal, OpenContext, Order,
    Predicate, QueryIndex, ROW, RankPlan, RankQuery, RankRequest, Result, RowMask, SCORE, Score,
    SegmentMeta, SegmentWriter, Stage, Task, TaskInput, bm25, function,
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use prost_types::Any;

use crate::lent::open_store;
use crate::rows::{MaskFilter, from_row_mask};
use crate::{plugin_error, scalar};

/// Lance's full text search index as a plugin: rows ranked by BM25, for one
/// match or a boolean combination of them, over one column or several.
#[derive(Debug, Default)]
pub struct FtsPlugin {
    inner: InvertedIndexPlugin,
}

/// The text of a constant argument, or `None` if it is not text.
fn text(argument: Option<&Literal>) -> Option<&str> {
    let strings = argument?.value.as_string_opt::<i32>()?;
    (strings.len() == 1 && strings.is_valid(0)).then(|| strings.value(0))
}

/// The query as Lance's own search takes it, with each column named by its
/// position, or `None` if that search cannot answer it.
fn translate(query: &RankQuery) -> Option<FtsQuery> {
    let mut terms = match &query.score {
        Score::Sum(terms) => terms.iter().collect::<Vec<_>>(),
        score => vec![score],
    };
    let penalty = match terms.last()? {
        Score::Scale(term, factor) if *factor < 0.0 => Some((scoring(term)?, -factor)),
        _ => None,
    };
    if penalty.is_some() {
        terms.pop();
    }

    let mut must_not = Vec::new();
    let mut must = Vec::new();
    let filter = match &query.filter {
        None => &[],
        Some(Predicate::And(terms)) => terms.as_slice(),
        Some(term) => std::slice::from_ref(term),
    };
    for predicate in filter {
        if let Predicate::Not(predicate) = predicate {
            must_not.push(matching(predicate)?);
        } else {
            // Its clauses can only require what they also score.
            let position = terms
                .iter()
                .position(|term| bm25::matches(term).as_ref() == Some(predicate))?;
            must.push(scoring(terms.remove(position))?);
        }
    }
    let should = terms.into_iter().map(scoring).collect::<Option<Vec<_>>>()?;

    let boolean = BooleanQuery {
        should,
        must,
        must_not,
    };
    let Some((negative, factor)) = penalty else {
        return Some(simplify(boolean));
    };
    // A penalty alone gives a row a score, which Lance's search does not.
    (!boolean.must.is_empty())
        .then(|| FtsQuery::Boost(BoostQuery::new(simplify(boolean), negative, Some(factor))))
}

fn simplify(mut query: BooleanQuery) -> FtsQuery {
    let scoring = query.should.len() + query.must.len();
    if scoring == 1 && query.must_not.is_empty() {
        query.should.append(&mut query.must);
        query.should.remove(0)
    } else {
        FtsQuery::Boolean(query)
    }
}

fn scoring(score: &Score) -> Option<FtsQuery> {
    let match_query = |score| match scoring(score) {
        Some(FtsQuery::Match(query)) => Some(query),
        _ => None,
    };
    Some(match score {
        Score::Call(call) if call.function == function::BM25 => FtsQuery::Match(match_call(call)?),
        Score::Scale(term, factor) if *factor >= 0.0 => {
            let query = match_query(term)?;
            let boost = query.boost * factor;
            FtsQuery::Match(query.with_boost(boost))
        }
        Score::Max(terms) => FtsQuery::MultiMatch(MultiMatchQuery {
            match_queries: terms.iter().map(match_query).collect::<Option<_>>()?,
        }),
        Score::Sum(terms) => FtsQuery::Boolean(BooleanQuery {
            should: terms.iter().map(scoring).collect::<Option<_>>()?,
            must: Vec::new(),
            must_not: Vec::new(),
        }),
        _ => return None,
    })
}

fn matching(predicate: &Predicate) -> Option<FtsQuery> {
    Some(match predicate {
        Predicate::Call(call) if call.function == function::MATCHES => {
            FtsQuery::Match(match_call(call)?)
        }
        Predicate::Or(terms) => FtsQuery::Boolean(BooleanQuery {
            should: terms.iter().map(matching).collect::<Option<_>>()?,
            must: Vec::new(),
            must_not: Vec::new(),
        }),
        _ => return None,
    })
}

fn match_call(call: &Call) -> Option<MatchQuery> {
    let (column, args) = call.column_first()?;
    let operator = match text(args.get(1).copied())? {
        "and" => Operator::And,
        "or" => Operator::Or,
        _ => return None,
    };
    let query = MatchQuery::new(text(args.first().copied())?.to_string());
    Some(
        query
            .with_column(Some(column.to_string()))
            .with_operator(operator),
    )
}

/// The match queries that `query` is made of.
fn leaves(query: &FtsQuery) -> Vec<&MatchQuery> {
    match query {
        FtsQuery::Match(query) => vec![query],
        FtsQuery::MultiMatch(query) => query.match_queries.iter().collect(),
        FtsQuery::Boost(query) => [&query.positive, &query.negative]
            .into_iter()
            .flat_map(|query| leaves(query))
            .collect(),
        FtsQuery::Boolean(query) => [&query.should, &query.must, &query.must_not]
            .into_iter()
            .flatten()
            .flat_map(leaves)
            .collect(),
        // `translate` makes no others.
        FtsQuery::Phrase(_) | FtsQuery::CombinedFields(_) => Vec::new(),
    }
}

fn granularity(segment: &SegmentMeta) -> Result<DocumentGranularity> {
    let details: InvertedIndexDetails =
        prost::Message::decode(segment.details.clone()).map_err(plugin_error)?;
    DocumentGranularity::try_from(details.document_granularity).map_err(plugin_error)
}

/// Whether a segment has the posting format that Lance writes today.
fn has_current_postings(segment: &SegmentMeta) -> Result<bool> {
    let details: InvertedIndexDetails =
        prost::Message::decode(segment.details.clone()).map_err(plugin_error)?;
    Ok(matches!(
        details.posting_format_version,
        Some(INVERTED_INDEX_VERSION_V2 | INVERTED_INDEX_VERSION_V3)
    ))
}

impl IndexStorage for FtsPlugin {
    fn descriptor(&self) -> IndexDescriptor {
        let details = Any::from_msg(&InvertedIndexDetails::default());
        scalar::descriptor(&self.inner, &details.unwrap_or_default())
    }
}

impl IndexPlugin for FtsPlugin {
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        Some(self)
    }

    fn as_build(&self) -> Option<&dyn BuildIndex> {
        Some(self)
    }
}

#[async_trait]
impl QueryIndex for FtsPlugin {
    fn functions(&self, segment: &SegmentMeta) -> Result<Vec<String>> {
        // Ranking the elements of a list needs a result column the contract
        // does not have.
        if granularity(segment)?.is_list_element() {
            return Ok(Vec::new());
        }
        Ok([function::BM25, function::MATCHES]
            .map(str::to_string)
            .to_vec())
    }

    fn plan_rank(
        &self,
        segments: &[ColumnSegment],
        query: &RankQuery,
        _: &Hints,
    ) -> Result<Option<RankPlan>> {
        let single = segments.len() == 1;
        // Lance's search over several columns reads only the current files.
        let current = segments
            .iter()
            .map(|segment| has_current_postings(&segment.segment))
            .collect::<Result<Vec<_>>>()?;
        if !query.highest_first || !(single || current.into_iter().all(|current| current)) {
            return Ok(None);
        }
        let Some(query) = translate(query) else {
            return Ok(None);
        };
        Ok(Some(RankPlan {
            needs_state: true,
            query: serde_json::to_vec(&query)?.into(),
        }))
    }

    async fn open(
        &self,
        segment: &SegmentMeta,
        context: OpenContext,
    ) -> Result<Arc<dyn IndexSegment>> {
        let segment = ColumnSegment {
            column: 0,
            segment: segment.clone(),
        };
        self.open_group(&[segment], vec![context]).await
    }

    async fn open_group(
        &self,
        segments: &[ColumnSegment],
        contexts: Vec<OpenContext>,
    ) -> Result<Arc<dyn IndexSegment>> {
        let opened = segments
            .iter()
            .zip(contexts)
            .map(|(segment, context)| async move {
                let (store, cache) = open_store(context);
                let index = InvertedIndex::load(store, None, &cache)
                    .in_domain_of_version(segment.segment.version)
                    .await
                    .map_err(plugin_error)?;
                Ok::<_, Error>(OpenIndex {
                    column: segment.column,
                    index,
                    _cache: cache,
                })
            });
        Ok(Arc::new(FtsSegments(try_join_all(opened).await?)))
    }
}

#[async_trait]
impl BuildIndex for FtsPlugin {
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>> {
        scalar::single_stage(&self.inner, job, done, Order::Row)
    }

    async fn run_task(
        &self,
        task: &Task,
        input: TaskInput,
        output: Arc<dyn SegmentWriter>,
    ) -> Result<Option<SegmentMeta>> {
        scalar::build(&self.inner, task, input, output.as_ref())
            .await
            .map(Some)
    }
}

struct OpenIndex {
    column: usize,
    index: Arc<InvertedIndex>,
    /// The index only holds a weak handle.
    _cache: LanceCache,
}

/// One segment, or several ranked as one.
struct FtsSegments(Vec<OpenIndex>);

/// The indices of each column, by position.
type Columns = BTreeMap<usize, Vec<Arc<InvertedIndex>>>;

fn tokens(index: &InvertedIndex, query: &MatchQuery) -> Result<Tokens> {
    let mut tokenizer = index.tokenizer_for_match_query(Some(0));
    try_collect_query_tokens(&query.terms, &mut tokenizer).map_err(plugin_error)
}

impl FtsSegments {
    fn columns(&self) -> Columns {
        let mut columns = Columns::new();
        for open in &self.0 {
            let indices = columns.entry(open.column).or_default();
            indices.push(open.index.clone());
        }
        columns
    }

    /// The same, but each index returns only the rows its mask allows.
    fn masked_columns(&self, masks: &[RowMask]) -> Result<Columns> {
        if masks.len() != self.0.len() {
            return Err(Error::Invalid(format!(
                "{} masks for {} segments",
                masks.len(),
                self.0.len()
            )));
        }
        let mut columns = Columns::new();
        for (open, mask) in self.0.iter().zip(masks) {
            let mut mask = from_row_mask(mask);
            if !open.index.deleted_fragments().is_empty() {
                let mut deleted = RowAddrTreeMap::default();
                for fragment in open.index.deleted_fragments() {
                    deleted.insert_fragment(fragment);
                }
                mask = mask & RowAddrMask::from_block(deleted);
            }
            let index = open
                .index
                .as_ref()
                .clone()
                .with_allowed_rows(Arc::new(mask));
            let indices = columns.entry(open.column).or_default();
            indices.push(Arc::new(index));
        }
        Ok(columns)
    }
}

/// How many documents of one column have each term of the query.
async fn statistics(
    column: usize,
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
) -> Result<bm25::Statistics> {
    let mut statistics = bm25::Statistics::default();
    let name = column.to_string();
    for leaf in leaves(query) {
        if leaf.column.as_deref() != Some(&name) {
            continue;
        }
        let tokens = tokens(&indices[0], leaf)?;
        let scorer = build_global_bm25_scorer(indices, &tokens, &FtsSearchParams::new(), None)
            .await
            .map_err(plugin_error)?;
        statistics.documents = scorer.num_docs as u64;
        statistics.total_terms = scorer.total_tokens;
        let counts = scorer.token_docs.into_iter();
        statistics
            .documents_with_term
            .extend(counts.map(|(term, documents)| (term, documents as u64)));
    }
    Ok(statistics)
}

fn scorer(statistics: bm25::Statistics) -> Arc<MemBM25Scorer> {
    let counts = statistics.documents_with_term.into_iter();
    Arc::new(MemBM25Scorer::new(
        statistics.total_terms,
        statistics.documents as usize,
        counts
            .map(|(term, documents)| (term, documents as usize))
            .collect(),
    ))
}

/// One match on one segment.
async fn search_match(
    index: &Arc<InvertedIndex>,
    query: &MatchQuery,
    params: FtsSearchParams,
    scorer: Arc<MemBM25Scorer>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    let prepared = prepare_bm25_query_with_operator(
        std::slice::from_ref(index),
        tokens(index, query)?,
        &params,
        query.operator,
        None,
        Some(scorer),
    )
    .await
    .map_err(plugin_error)?;
    let hits = index
        .bm25_search_prepared_documents_with_memory(
            Arc::new(prepared),
            Arc::new(params),
            query.operator,
            Arc::new(MaskFilter(Arc::new(RowAddrMask::all_rows()))),
            Arc::new(NoOpMetricsCollector),
            None,
            None,
        )
        .await
        .map_err(plugin_error)?;
    Ok(hits
        .rows
        .iter()
        .map(|hit| (hit.row_id, hit.score.0 * query.boost))
        .unzip())
}

#[async_trait]
impl IndexSegment for FtsSegments {
    async fn rank_state(&self, query: Bytes) -> Result<Bytes> {
        let query: FtsQuery = serde_json::from_slice(&query)?;
        let columns = self.columns();
        let counts = columns
            .iter()
            .map(|(column, indices)| statistics(*column, indices, &query));
        bm25::encode(&try_join_all(counts).await?)
    }

    async fn rank(&self, request: RankRequest) -> Result<BatchStream> {
        let query: FtsQuery = serde_json::from_slice(&request.query)?;
        let state = request
            .state
            .ok_or_else(|| Error::Invalid("BM25 needs the counts of the table".to_string()))?;
        let columns = self.masked_columns(&request.masks)?;
        let scorers = bm25::decode(&state)?;
        if scorers.len() != columns.len() {
            return Err(Error::Invalid(format!(
                "counts for {} columns, but the query has {}",
                scorers.len(),
                columns.len()
            )));
        }
        let mut scorers = scorers.into_iter().map(scorer);
        let params = FtsSearchParams::new().with_limit(request.k);
        // The mask is applied by each index.
        let everything = Arc::new(MaskFilter(Arc::new(RowAddrMask::all_rows())));
        let metrics = Arc::new(NoOpMetricsCollector);

        let mut indices = columns.values();
        let (rows, scores) = match (indices.next(), indices.next(), scorers.next()) {
            (Some(indices), None, Some(scorer)) => match (&query, indices.as_slice()) {
                (FtsQuery::Match(query), [index]) => {
                    search_match(index, query, params, scorer).await?
                }
                _ => compound_search_with_base_scorer(
                    indices, &query, &params, everything, metrics, scorer,
                )
                .await
                .map_err(plugin_error)?,
            },
            (_, _, first) => {
                let names = columns.keys().map(usize::to_string);
                let scorers = first.into_iter().chain(scorers);
                let scorers = names.zip(scorers).collect::<HashMap<_, _>>();
                let columns = columns
                    .into_iter()
                    .map(|(column, indices)| (column.to_string(), indices))
                    .collect::<Vec<_>>();
                cross_column_compound_search_with_base_scorers(
                    &columns, &query, &params, everything, metrics, &scorers,
                )
                .await
                .map_err(plugin_error)?
            }
        };

        let schema = Schema::new(vec![
            Field::new(ROW, DataType::UInt64, false),
            Field::new(SCORE, DataType::Float32, false),
        ]);
        let rows = Arc::new(UInt64Array::from(rows));
        let scores = Arc::new(Float32Array::from(scores));
        let batch = RecordBatch::try_new(Arc::new(schema), vec![rows, scores])?;
        Ok(futures::stream::once(async move { Ok(batch) }).boxed())
    }
}
