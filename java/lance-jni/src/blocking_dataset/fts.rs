// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::DataType;
use jni::JNIEnv;
use jni::objects::{JObject, JString, JValue};
use jni::sys::jint;
use lance::dataset::retrieval::{
    MaskDomain, ResolvedFtsTarget, resolve_fts_target, search_fts_segments,
};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::inverted::{
    DocumentGranularity, MemBM25Scorer,
    query::{FtsQuery, FtsSearchParams, Operator, Tokens, try_collect_query_tokens},
};

use super::clone_dataset;
use crate::block_on;
use crate::blocking_scanner::build_full_text_search_query;
use crate::error::{Error, Result};
use crate::traits::FromJString;

struct ExactMatch {
    target: ResolvedFtsTarget,
    tokens: Tokens,
    operator: Operator,
}

fn resolve_match(
    env: &mut JNIEnv,
    dataset: &JObject,
    name: JString,
    query: JObject,
) -> Result<ExactMatch> {
    let FtsQuery::Match(query) = build_full_text_search_query(env, query)? else {
        return Err(Error::input_error("Expected a single Match query".into()));
    };
    if query.expands_vocabulary()
        || query.boost != 1.0
        || query.prefix_length != 0
        || query
            .document_granularity
            .is_some_and(|g| g != DocumentGranularity::Row)
    {
        return Err(Error::input_error(
            "BM25 segment search requires an exact row-level Match with unit boost and no prefix"
                .into(),
        ));
    }
    let column = query
        .column
        .as_deref()
        .ok_or_else(|| Error::input_error("Missing Match column".into()))?;
    let dataset = Arc::new(clone_dataset(env, dataset)?.inner);
    let name = name.extract(env)?;
    if !dataset.schema().fields.iter().any(|field| {
        field.name == column
            && matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8)
            && field.logical_type != lance_core::datatypes::LogicalType::from("json")
    }) {
        return Err(Error::input_error(
            "Expected a top-level UTF-8 text column".into(),
        ));
    }
    // Resolve the entire snapshot. Segment-only resolution omits unindexed fragments.
    let target = block_on(resolve_fts_target(
        &dataset,
        column,
        DocumentGranularity::Row,
        Some(&name),
        None,
        None,
        &NoOpMetricsCollector,
    ))?;
    if target.force_full_flat
        || !target.uncovered_fragments.is_empty()
        || target.stale_overlay_addrs.is_some()
    {
        return Err(Error::input_error(format!(
            "Index '{name}' requires flat replay for this snapshot"
        )));
    }
    let segment = target
        .segments
        .first()
        .ok_or_else(|| Error::input_error(format!("No segments in index '{name}'")))?;
    let mut tokenizer = segment.index.tokenizer_for_match_query(query.fuzziness);
    let tokens = try_collect_query_tokens(&query.terms, &mut tokenizer)?;
    Ok(ExactMatch {
        target,
        tokens,
        operator: query.operator,
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetBm25Scorer<'local>(
    mut env: JNIEnv<'local>,
    dataset: JObject,
    name: JString,
    query: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, get_scorer(&mut env, &dataset, name, query))
}

fn get_scorer<'local>(
    env: &mut JNIEnv<'local>,
    dataset: &JObject,
    name: JString,
    query: JObject,
) -> Result<JObject<'local>> {
    let ExactMatch {
        target,
        tokens,
        operator,
    } = resolve_match(env, dataset, name, query)?;
    let params = FtsSearchParams::default().with_fuzziness(Some(0));
    let prepared =
        block_on(target.prepare_query(tokens, &params, operator, None, &NoOpMetricsCollector))?;
    let scorer = prepared.scorer();
    let total = i64::try_from(scorer.total_tokens)
        .map_err(|_| Error::input_error("Token count exceeds Java long range".into()))?;
    let docs = i64::try_from(scorer.num_docs)
        .map_err(|_| Error::input_error("Document count exceeds Java long range".into()))?;
    let frequencies = env.new_object("java/util/HashMap", "()V", &[])?;
    let map = env.get_map(&frequencies)?;
    for (term, count) in &scorer.token_docs {
        let key = env.auto_local(env.new_string(term)?);
        let value = env.new_object("java/lang/Long", "(J)V", &[JValue::Long(*count as i64)])?;
        let value = env.auto_local(value);
        map.put(env, &key, &value)?;
    }
    Ok(env.new_object(
        "org/lance/index/scalar/Bm25Scorer",
        "(JJLjava/util/Map;)V",
        &[
            JValue::Long(total),
            JValue::Long(docs),
            JValue::Object(&frequencies),
        ],
    )?)
}

fn read_scorer(env: &mut JNIEnv, scorer: &JObject) -> Result<MemBM25Scorer> {
    let total = env.call_method(scorer, "getTotalTokens", "()J", &[])?.j()?;
    let docs = env.call_method(scorer, "getNumDocs", "()J", &[])?.j()?;
    let frequencies = env
        .call_method(scorer, "getTokenDocs", "()Ljava/util/Map;", &[])?
        .l()?;
    let map = env.get_map(&frequencies)?;
    let mut iter = map.iter(env)?;
    let mut token_docs = HashMap::new();
    while let Some((key, value)) = iter.next(env)? {
        let key = env.auto_local(JString::from(key));
        let value = env.auto_local(value);
        let term: String = env.get_string(&key)?.into();
        let count = env.call_method(&value, "longValue", "()J", &[])?.j()?;
        token_docs.insert(
            term,
            usize::try_from(count)
                .map_err(|_| Error::input_error("Invalid document frequency".into()))?,
        );
    }
    Ok(MemBM25Scorer::new(
        total as u64,
        usize::try_from(docs).map_err(|_| Error::input_error("Invalid document count".into()))?,
        token_docs,
    ))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeSearchFtsSegments<'local>(
    mut env: JNIEnv<'local>,
    dataset: JObject,
    name: JString,
    query: JObject,
    global_scorer: JObject,
    limit: jint,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        search_segments(&mut env, &dataset, name, query, global_scorer, limit)
    )
}

fn search_segments<'local>(
    env: &mut JNIEnv<'local>,
    dataset: &JObject,
    name: JString,
    query: JObject,
    global_scorer: JObject,
    limit: jint,
) -> Result<JObject<'local>> {
    let ExactMatch {
        target,
        tokens,
        operator,
    } = resolve_match(env, dataset, name, query)?;
    let scorer = if global_scorer.is_null() {
        None
    } else {
        Some(Arc::new(read_scorer(env, &global_scorer)?))
    };
    let params = FtsSearchParams::default()
        .with_fuzziness(Some(0))
        .with_limit(Some(limit as usize));
    let hits = block_on(search_fts_segments(
        &target,
        tokens,
        params,
        operator,
        None,
        MaskDomain::RowId,
        scorer,
        Arc::new(NoOpMetricsCollector),
    ))?;
    let ids = hits
        .row_ids
        .into_iter()
        .map(|id| id as i64)
        .collect::<Vec<_>>();
    let row_ids = env.new_long_array(ids.len() as jint)?;
    env.set_long_array_region(&row_ids, 0, &ids)?;
    let scores = env.new_float_array(hits.scores.len() as jint)?;
    env.set_float_array_region(&scores, 0, &hits.scores)?;
    Ok(env.new_object(
        "org/lance/index/scalar/FtsCandidates",
        "([J[F)V",
        &[JValue::Object(&row_ids), JValue::Object(&scores)],
    )?)
}
