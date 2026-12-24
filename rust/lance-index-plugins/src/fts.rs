// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use lance_core::cache::LanceCache;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::query::{
    FtsSearchParams, Operator, Tokens, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, InvertedIndex, InvertedIndexPlugin, MemBM25Scorer,
    build_global_bm25_scorer, prepare_bm25_query_with_operator,
};
use lance_index_api::{
    BatchStream, BuildIndex, BuildJob, Clause, Error, Finished, Hints, IndexDescriptor,
    IndexPlugin, IndexSegment, IndexStorage, Literal, OpenContext, OperatorPattern, Order,
    QueryIndex, ROW, RankPlan, RankRequest, Result, SCORE, SegmentMeta, SegmentWriter, Stage, Task,
    TaskInput, bm25, function,
};
use lance_select::{RowAddrMask, RowAddrTreeMap};
use prost_types::Any;
use serde::{Deserialize, Serialize};

use crate::lent::open_store;
use crate::rows::{MaskFilter, from_row_mask};
use crate::{plugin_error, scalar};

/// Lance's full text search index as a plugin: rows ranked by BM25.
#[derive(Debug, Default)]
pub struct FtsPlugin {
    inner: InvertedIndexPlugin,
}

/// This plugin's private encoding of a planned match query.
#[derive(Debug, Serialize, Deserialize)]
struct Query {
    text: String,
    all_terms: bool,
}

impl Query {
    fn operator(&self) -> Operator {
        if self.all_terms {
            Operator::And
        } else {
            Operator::Or
        }
    }
}

/// The text of a constant argument, or `None` if it is not text.
fn text(argument: Option<&Literal>) -> Option<&str> {
    let strings = argument?.value.as_string_opt::<i32>()?;
    (strings.len() == 1 && strings.is_valid(0)).then(|| strings.value(0))
}

fn granularity(segment: &SegmentMeta) -> Result<DocumentGranularity> {
    let details: InvertedIndexDetails =
        prost::Message::decode(segment.details.clone()).map_err(plugin_error)?;
    DocumentGranularity::try_from(details.document_granularity).map_err(plugin_error)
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
    fn operators(&self, segment: &SegmentMeta) -> Result<Vec<OperatorPattern>> {
        // Ranking the elements of a list needs a result column the contract
        // does not have.
        if granularity(segment)?.is_list_element() {
            return Ok(Vec::new());
        }
        Ok(vec![OperatorPattern::new(function::BM25, 0)])
    }

    fn plan_rank(&self, _: &SegmentMeta, clause: &Clause, _: &Hints) -> Result<Option<RankPlan>> {
        if clause.function != function::BM25 || clause.key_arg != 0 {
            return Ok(None);
        }
        let (Some(query), Some(operator)) = (text(clause.args.first()), text(clause.args.get(1)))
        else {
            return Ok(None);
        };
        let query = Query {
            text: query.to_string(),
            all_terms: match operator {
                "and" => true,
                "or" => false,
                _ => return Ok(None),
            },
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
        let (store, cache) = open_store(context);
        let index = InvertedIndex::load(store, None, &cache)
            .in_domain_of_version(segment.version)
            .await
            .map_err(plugin_error)?;
        Ok(Arc::new(FtsSegment {
            index,
            _cache: cache,
        }))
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

struct FtsSegment {
    index: Arc<InvertedIndex>,
    /// The index only holds a weak handle.
    _cache: LanceCache,
}

impl FtsSegment {
    fn tokens(&self, query: &Query) -> Result<Tokens> {
        let mut tokenizer = self.index.tokenizer_for_match_query(Some(0));
        try_collect_query_tokens(&query.text, &mut tokenizer).map_err(plugin_error)
    }
}

#[async_trait]
impl IndexSegment for FtsSegment {
    async fn rank_state(&self, query: Bytes) -> Result<Bytes> {
        let query: Query = serde_json::from_slice(&query)?;
        let scorer = build_global_bm25_scorer(
            std::slice::from_ref(&self.index),
            &self.tokens(&query)?,
            &FtsSearchParams::new(),
            None,
        )
        .await
        .map_err(plugin_error)?;
        bm25::Statistics {
            documents: scorer.num_docs as u64,
            total_terms: scorer.total_tokens,
            documents_with_term: scorer
                .token_docs
                .into_iter()
                .map(|(term, documents)| (term, documents as u64))
                .collect(),
        }
        .encode()
    }

    async fn rank(&self, request: RankRequest) -> Result<BatchStream> {
        let query: Query = serde_json::from_slice(&request.query)?;
        let state = request
            .state
            .ok_or_else(|| Error::Invalid("BM25 needs the counts of the table".to_string()))?;
        let total = bm25::Statistics::decode(&state)?;
        let tokens = self.tokens(&query)?;
        let scorer = MemBM25Scorer::new(
            total.total_terms,
            total.documents as usize,
            total
                .documents_with_term
                .into_iter()
                .map(|(term, documents)| (term, documents as usize))
                .collect(),
        );
        let params = FtsSearchParams::new().with_limit(request.k);
        let prepared = prepare_bm25_query_with_operator(
            std::slice::from_ref(&self.index),
            tokens,
            &params,
            query.operator(),
            None,
            Some(Arc::new(scorer)),
        )
        .await
        .map_err(plugin_error)?;

        let mut mask = from_row_mask(&request.mask);
        if !self.index.deleted_fragments().is_empty() {
            let mut deleted = RowAddrTreeMap::default();
            for fragment in self.index.deleted_fragments() {
                deleted.insert_fragment(fragment);
            }
            mask = mask & RowAddrMask::from_block(deleted);
        }
        let hits = self
            .index
            .bm25_search_prepared_documents_with_memory(
                Arc::new(prepared),
                Arc::new(params),
                query.operator(),
                Arc::new(MaskFilter(Arc::new(mask))),
                Arc::new(NoOpMetricsCollector),
                None,
                None,
            )
            .await
            .map_err(plugin_error)?
            .rows;

        let rows = UInt64Array::from_iter_values(hits.iter().map(|hit| hit.row_id));
        let scores = Float32Array::from_iter_values(hits.iter().map(|hit| hit.score.0));
        let schema = Schema::new(vec![
            Field::new(ROW, DataType::UInt64, false),
            Field::new(SCORE, DataType::Float32, false),
        ]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(rows), Arc::new(scores)])?;
        Ok(futures::stream::once(async move { Ok(batch) }).boxed())
    }
}
