// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Float32Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt, stream};
use jni::JNIEnv;
use jni::objects::{JByteArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jint, jlong};
use lance::dataset::retrieval::{CheckedIndexedBm25, MaskDomain};
use lance::index::DatasetIndexExt;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::FullTextSearchQuery;
use lance_io::ffi::to_ffi_arrow_array_stream;
use lance_io::stream::RecordBatchStreamAdapter;
use uuid::Uuid;

use super::clone_dataset;
use crate::blocking_scanner::build_full_text_search_query;
use crate::error::catch_panic;
use crate::{Error, JNIEnvExt, RT, Result, block_on};

const HANDLE: &str = "nativeHandle";

struct Context {
    checked: CheckedIndexedBm25,
    ordinals: HashMap<Uuid, u64>,
    metadata: HashMap<String, String>,
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativePrepareIndexedBm25<'local>(
    mut env: JNIEnv<'local>,
    dataset: JObject,
    query: JObject,
    options: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        catch_panic("preparing indexed BM25", || {
            prepare(&mut env, dataset, query, options)
        })
    )
}

fn prepare<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    query: JObject,
    options: JObject,
) -> Result<JObject<'local>> {
    let dataset = Arc::new(clone_dataset(env, &java_dataset)?.inner);
    let expected = env.get_string_from_method(&options, "getExpectedSnapshotIdentity")?;
    let identity = dataset.snapshot_identity().ok_or_else(|| {
        Error::input_error("pinned snapshot has no immutable snapshot identity".to_owned())
    })?;
    if identity.as_str() != expected {
        return Err(Error::input_error(
            "expectedSnapshotIdentity mismatch".to_owned(),
        ));
    }

    let index_name = env.get_string_from_method(&options, "getIndexName")?;
    let budget = env.get_int_as_usize_from_method(&options, "getMaxImportBytes")?;
    let stats = env
        .call_method(
            &options,
            "getStatistics",
            "()Lorg/lance/ipc/FtsGlobalStatistics;",
            &[],
        )?
        .l()?;
    // Check the length before any copy, including the defensive copy made by toBytes().
    let bytes = JByteArray::from(env.get_field(stats, "protobuf", "[B")?.l()?);
    let size = env.get_array_length(&bytes)? as usize;
    if size > budget {
        return Err(Error::input_error(format!(
            "statistics has {size} bytes, exceeding maxImportBytes {budget}"
        )));
    }
    let payload = env.convert_byte_array(bytes)?;
    let query = FullTextSearchQuery::new_query(build_full_text_search_query(env, query)?);
    let checked = block_on(CheckedIndexedBm25::try_from_bytes(
        dataset,
        &index_name,
        &query,
        &payload,
        budget,
    ))?;

    // The checked set is UUID-sorted. Use the native corpus order for tie breaking.
    let segments = block_on(checked.dataset().load_indices_by_name(&index_name))?;
    let ordinals: HashMap<_, _> = segments
        .iter()
        .enumerate()
        .map(|(i, s)| (s.uuid, i as u64))
        .collect();
    if ordinals.len() != segments.len()
        || ordinals.len() != checked.corpus_segment_uuids().len()
        || !checked
            .corpus_segment_uuids()
            .iter()
            .all(|id| ordinals.contains_key(id))
    {
        return Err(Error::input_error(
            "ordered FTS corpus differs from checked corpus".to_owned(),
        ));
    }
    let count = jint::try_from(segments.len())
        .map_err(|_| Error::input_error("segment count exceeds Java array capacity".to_owned()))?;
    let order = env.new_object_array(count, "java/lang/String", JObject::null())?;
    for (i, segment) in (0..count).zip(segments) {
        let uuid = env.auto_local(env.new_string(segment.uuid.to_string())?);
        env.set_object_array_element(&order, i, &uuid)?;
    }
    let stable = checked.dataset().manifest().uses_stable_row_ids();
    let metadata = [
        ("contract", "checked-indexed-match-v1".to_owned()),
        ("snapshot_identity", identity.to_string()),
        (
            "dataset_version",
            checked.dataset().version_id().to_string(),
        ),
        ("index_name", index_name),
        ("column", checked.column().to_owned()),
        (
            "row_id_mode",
            if stable { "stable" } else { "physical" }.to_owned(),
        ),
        ("coordinate_domain", "row_id".to_owned()),
        ("score_domain", "bm25".to_owned()),
        ("granularity", "row".to_owned()),
        (
            "rank_policy",
            if stable {
                "score_rowaddr"
            } else {
                "segment_ordinal_rank"
            }
            .to_owned(),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (format!("lance.fts.{key}"), value))
    .collect();

    let identity = env.new_string(identity.as_str())?;
    let object = env.new_object(
        "org/lance/ipc/CheckedIndexedBm25",
        "(Lorg/lance/Dataset;Ljava/lang/String;[Ljava/lang/String;)V",
        &[
            JValue::Object(&java_dataset),
            JValue::Object(&identity),
            JValue::Object(&order),
        ],
    )?;
    let context = Arc::new(Context {
        checked,
        ordinals,
        metadata,
    });
    // SAFETY: the Java constructor initializes an empty handle, owned until close().
    unsafe { env.set_rust_field(&object, HANDLE, context) }?;
    Ok(object)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_CheckedIndexedBm25_nativeSearch(
    mut env: JNIEnv,
    object: JObject,
    ids: JObjectArray,
    limit: JObject,
    address: jlong,
) {
    ok_or_throw_without_return!(
        env,
        catch_panic("opening indexed BM25 reader", || {
            search(&mut env, object, ids, limit, address)
        })
    );
}

fn search(
    env: &mut JNIEnv,
    object: JObject,
    ids: JObjectArray,
    limit: JObject,
    address: jlong,
) -> Result<()> {
    // SAFETY: the Java context holds its read lock until the stream is exported.
    let context = unsafe { env.get_rust_field::<_, _, Arc<Context>>(object, HANDLE) }?.clone();
    let limit = env
        .get_int_opt(&limit)?
        .map(|v| {
            usize::try_from(v).map_err(|_| Error::input_error(format!("negative segmentLimit {v}")))
        })
        .transpose()?;
    let count = env.get_array_length(&ids)?;
    let mut assigned = Vec::with_capacity(count as usize);
    for i in 0..count {
        let id = env.get_object_array_element(&ids, i)?;
        let id = env.auto_local(JString::from(id));
        let id: String = env.get_string(&id)?.into();
        assigned.push(Uuid::parse_str(&id).map_err(|e| Error::input_error(e.to_string()))?);
    }

    // Validate the complete assignment before returning any candidates, even for limit zero.
    block_on(context.checked.search_indexed_segments(
        &assigned,
        Some(0),
        None,
        MaskDomain::RowId,
        Arc::new(NoOpMetricsCollector),
    ))?;
    if limit == Some(0) {
        assigned.clear();
    }
    assigned.sort_unstable_by_key(|id| context.ordinals[id]);
    let mut metadata = context.metadata.clone();
    metadata.insert(
        "lance.fts.segment_limit".to_owned(),
        limit.map_or_else(|| "null".to_owned(), |v| v.to_string()),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("score", DataType::Float32, false),
            Field::new("segment_uuid", DataType::Utf8, false),
            Field::new("segment_ordinal", DataType::UInt64, false),
            Field::new("segment_rank", DataType::UInt64, false),
        ],
        metadata,
    ));

    // Stream one segment at a time. A single multi-segment native limit would
    // truncate the worker's candidates instead of applying the budget per segment.
    let batch_schema = schema.clone();
    let batches = stream::iter(assigned)
        .then(move |id| search_segment(context.clone(), batch_schema.clone(), id, limit))
        .try_filter(|batch| futures::future::ready(batch.num_rows() > 0))
        .boxed();
    let stream = to_ffi_arrow_array_stream(
        RecordBatchStreamAdapter::new(schema, batches),
        RT.handle().clone(),
    )?;
    // SAFETY: Java passes a freshly allocated, empty ArrowArrayStream on every call.
    unsafe { std::ptr::write_unaligned(address as *mut _, stream) }
    Ok(())
}

async fn search_segment(
    context: Arc<Context>,
    schema: SchemaRef,
    id: Uuid,
    limit: Option<usize>,
) -> lance::Result<RecordBatch> {
    let hits = context
        .checked
        .search_indexed_segments(
            &[id],
            limit,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await?;
    let n = hits.row_ids.len();
    let uuid = id.to_string();
    if n > i32::MAX as usize / uuid.len() {
        return Err(lance::Error::invalid_input(
            "segment UUIDs exceed Arrow UTF8 offset capacity",
        ));
    }
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from(hits.row_ids)),
            Arc::new(Float32Array::from(hits.scores)),
            Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                uuid.as_str(),
                n,
            ))),
            Arc::new(UInt64Array::from(vec![context.ordinals[&id]; n])),
            Arc::new(UInt64Array::from_iter_values(0..n as u64)),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_CheckedIndexedBm25_nativeClose(
    mut env: JNIEnv,
    object: JObject,
) {
    // SAFETY: close() holds the exclusive Java lock and only takes a nonempty handle.
    let result = unsafe { env.take_rust_field::<_, _, Arc<Context>>(object, HANDLE) };
    ok_or_throw_without_return!(env, result.map_err(Error::from));
}
