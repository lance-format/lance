// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use crate::arrow_compat::{aggregate_input, widen_stream_for_java, widened_schema};
use crate::error::{Error, JavaExceptionClass, Result, catch_panic};
use crate::ffi::JNIEnvExt;
use crate::traits::{FromJObjectWithEnv, import_vec_from_method, import_vec_to_rust};
use arrow::array::{ArrayRef, FixedSizeListArray, Float32Array};
use arrow::ffi::FFI_ArrowSchema;
use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_schema::{DataType, Field, SchemaRef};
use jni::objects::{JByteArray, JClass, JLongArray, JObject, JString, JValueGen};
use jni::sys::{JNI_TRUE, jboolean, jbyteArray, jint};
use jni::{JNIEnv, sys::jlong};
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::scanner::{
    AggregateExpr, AggregateSplitPlan, ColumnOrdering, DatasetRecordBatchStream,
    ExecutionStatsCallback, ExecutionSummaryCounts, FragmentSlice, IndexSplitPolicy,
    LateMaterialization, MaterializationStyle, MetadataExecutionError, MetadataHandle,
    MetadataRequest, OrderedIndexMode, PartialScanOptions, Scanner, SplitOptions, TrackTotalHits,
    scan_partial_state_with_options,
};
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::{
    DocumentGranularity,
    query::{
        BooleanQuery as FtsBooleanQuery, BoostQuery as FtsBoostQuery,
        CombinedFieldsQuery as FtsCombinedFieldsQuery, FtsQuery, MatchQuery as FtsMatchQuery,
        MultiMatchQuery as FtsMultiMatchQuery, Occur as FtsOccur, PhraseQuery as FtsPhraseQuery,
    },
};
use lance_io::ffi::to_ffi_arrow_array_stream;
use lance_io::stream::{RecordBatchStream, reader_to_stream};
use lance_linalg::distance::DistanceType;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use uuid::Uuid;

use crate::{
    RT, block_on,
    blocking_dataset::{BlockingDataset, NATIVE_DATASET, clone_dataset},
    session::session_from_java,
    traits::IntoJava,
    utils::{extract_base_store_params, extract_storage_options, parse_approx_mode},
};

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_ScanOptions_nativeDefaultBatchReadahead(
    mut env: JNIEnv,
    _class: JClass,
) -> jint {
    let count = std::panic::catch_unwind(Scanner::default_batch_readahead)
        .map_err(|_| Error::runtime_error("Failed to resolve the default batch readahead".into()))
        .and_then(|n| {
            jint::try_from(n).map_err(|_| {
                Error::input_error(format!(
                    "Default batch readahead {n} exceeds Java's int range"
                ))
            })
        });
    ok_or_throw_with_return!(env, count, 0)
}

pub const NATIVE_SCANNER: &str = "nativeScannerHandle";

#[derive(Clone)]
pub struct BlockingScanner {
    pub(crate) inner: Arc<Scanner>,
    stats: Option<Arc<Mutex<Option<ExecutionSummaryCounts>>>>,
}

impl BlockingScanner {
    pub fn create(mut scanner: Scanner, collect_stats: bool) -> Self {
        let stats = collect_stats.then(|| {
            let stats = Arc::new(Mutex::new(None));
            let stats_for_callback = stats.clone();
            let callback: ExecutionStatsCallback = Arc::new(move |counts| {
                let mut guard = stats_for_callback.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some(counts.clone());
            });
            scanner.scan_stats_callback(callback);
            stats
        });

        Self {
            inner: Arc::new(scanner),
            stats,
        }
    }

    fn reset_stats(&self) {
        if let Some(stats) = &self.stats {
            *stats.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    pub fn open_stream(&self) -> Result<DatasetRecordBatchStream> {
        self.reset_stats();
        let res = block_on(self.inner.try_into_stream())?;
        Ok(res)
    }

    pub fn schema(&self) -> Result<SchemaRef> {
        let res = block_on(self.inner.schema())?;
        Ok(res)
    }

    pub fn count_rows(&self) -> Result<u64> {
        let res = block_on(self.inner.count_rows())?;
        Ok(res)
    }

    pub fn get_stats(&self) -> Option<ExecutionSummaryCounts> {
        self.stats
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

///////////////////
// Shared Helpers //
///////////////////

/// Build FTS query from Java FullTextQuery object
/// Made pub(crate) to be reused by async_scanner
pub(crate) fn build_full_text_search_query<'a>(
    env: &mut JNIEnv<'a>,
    java_obj: JObject,
) -> Result<FtsQuery> {
    let type_obj = env
        .call_method(
            &java_obj,
            "getType",
            "()Lorg/lance/ipc/FullTextQuery$Type;",
            &[],
        )?
        .l()?;
    let type_name = env.get_string_from_method(&type_obj, "name")?;

    match type_name.as_str() {
        "MATCH" => {
            let query_text = env.get_string_from_method(&java_obj, "getQueryText")?;
            let column = env.get_string_from_method(&java_obj, "getColumn")?;
            let boost = env.get_f32_from_method(&java_obj, "getBoost")?;
            let fuzziness = env.get_optional_u32_from_method(&java_obj, "getFuzziness")?;
            let max_expansions = env.get_int_as_usize_from_method(&java_obj, "getMaxExpansions")?;
            let operator = env.get_fts_operator_from_method(&java_obj)?;
            let prefix_length = env.get_u32_from_method(&java_obj, "getPrefixLength")?;
            let document_granularity = get_document_granularity(env, &java_obj)?;

            let mut query = FtsMatchQuery::new(query_text);
            query = query.with_column(Some(column));
            query = query
                .with_boost(boost)
                .with_fuzziness(fuzziness)
                .with_max_expansions(max_expansions)
                .with_operator(operator)
                .with_prefix_length(prefix_length);
            if let Some(document_granularity) = document_granularity {
                query = query.with_document_granularity(document_granularity);
            }

            Ok(FtsQuery::Match(query))
        }
        "MATCH_PHRASE" => {
            let query_text = env.get_string_from_method(&java_obj, "getQueryText")?;
            let column = env.get_string_from_method(&java_obj, "getColumn")?;
            let slop = env.get_u32_from_method(&java_obj, "getSlop")?;
            let allow_text_fallback =
                env.get_boolean_from_method(&java_obj, "isAllowTextFallback")?;
            let document_granularity = get_document_granularity(env, &java_obj)?;

            let mut query = FtsPhraseQuery::new(query_text);
            query = query.with_column(Some(column));
            query = query
                .with_slop(slop)
                .with_allow_text_fallback(allow_text_fallback);
            if let Some(document_granularity) = document_granularity {
                query = query.with_document_granularity(document_granularity);
            }

            Ok(FtsQuery::Phrase(query))
        }
        "MULTI_MATCH" => {
            let query_text = env.get_string_from_method(&java_obj, "getQueryText")?;
            let columns: Vec<String> =
                import_vec_from_method(env, &java_obj, "getColumns", |env, elem| {
                    let jstr = JString::from(elem);
                    let value: String = env.get_string(&jstr)?.into();
                    Ok(value)
                })?;

            let boosts: Option<Vec<f32>> =
                env.get_optional_from_method(&java_obj, "getBoosts", |env, list_obj| {
                    import_vec_to_rust(env, &list_obj, |env, elem| {
                        env.get_f32_from_method(&elem, "floatValue")
                    })
                })?;
            let operator = env.get_fts_operator_from_method(&java_obj)?;

            let mut query = FtsMultiMatchQuery::try_new(query_text, columns)?;
            if let Some(boosts) = boosts {
                query = query.try_with_boosts(boosts)?;
            }
            query = query.with_operator(operator);

            Ok(FtsQuery::MultiMatch(query))
        }
        "COMBINED_FIELDS" => {
            let query_text = env.get_string_from_method(&java_obj, "getQueryText")?;
            let columns: Vec<String> =
                import_vec_from_method(env, &java_obj, "getColumns", |env, elem| {
                    let jstr = JString::from(elem);
                    let value: String = env.get_string(&jstr)?.into();
                    Ok(value)
                })?;

            let boosts: Option<Vec<f32>> =
                env.get_optional_from_method(&java_obj, "getBoosts", |env, list_obj| {
                    import_vec_to_rust(env, &list_obj, |env, elem| {
                        env.get_f32_from_method(&elem, "floatValue")
                    })
                })?;
            let operator = env.get_fts_operator_from_method(&java_obj)?;

            // Column uniqueness and boost (>= 1) validation live in the Rust core;
            // `?` surfaces those errors across the JNI boundary.
            let mut query = FtsCombinedFieldsQuery::try_new(query_text, columns)?;
            if let Some(boosts) = boosts {
                query = query.try_with_boosts(boosts)?;
            }
            query = query.with_operator(operator);

            Ok(FtsQuery::CombinedFields(query))
        }
        "BOOST" => {
            let positive_obj = env
                .call_method(
                    &java_obj,
                    "getPositive",
                    "()Lorg/lance/ipc/FullTextQuery;",
                    &[],
                )?
                .l()?;
            if positive_obj.is_null() {
                return Err(Error::input_error(
                    "positive query must not be null in BOOST FullTextQuery".to_string(),
                ));
            }
            let negative_obj = env
                .call_method(
                    &java_obj,
                    "getNegative",
                    "()Lorg/lance/ipc/FullTextQuery;",
                    &[],
                )?
                .l()?;
            if negative_obj.is_null() {
                return Err(Error::input_error(
                    "negative query must not be null in BOOST FullTextQuery".to_string(),
                ));
            }

            let positive = build_full_text_search_query(env, positive_obj)?;
            let negative = build_full_text_search_query(env, negative_obj)?;
            let negative_boost = env.get_f32_from_method(&java_obj, "getNegativeBoost")?;

            let query = FtsBoostQuery::new(positive, negative, Some(negative_boost));
            Ok(FtsQuery::Boost(query))
        }
        "BOOLEAN" => {
            let clauses: Vec<(FtsOccur, FtsQuery)> =
                import_vec_from_method(env, &java_obj, "getClauses", |env, clause_obj| {
                    let occur = env.get_occur_from_method(&clause_obj)?;

                    let query_obj = env
                        .call_method(
                            &clause_obj,
                            "getQuery",
                            "()Lorg/lance/ipc/FullTextQuery;",
                            &[],
                        )?
                        .l()?;
                    if query_obj.is_null() {
                        return Err(Error::input_error(
                            "BooleanClause query must not be null".to_string(),
                        ));
                    }
                    let query = build_full_text_search_query(env, query_obj)?;
                    Ok((occur, query))
                })?;

            let boolean_query = FtsBooleanQuery::new(clauses);
            Ok(FtsQuery::Boolean(boolean_query))
        }
        other => Err(Error::input_error(format!(
            "Unsupported FullTextQuery type: {}",
            other
        ))),
    }
}

fn get_document_granularity(
    env: &mut JNIEnv<'_>,
    java_obj: &JObject,
) -> Result<Option<DocumentGranularity>> {
    env.get_optional_from_method(
        java_obj,
        "getDocumentGranularity",
        |env, granularity_obj| {
            let value = env.get_string_from_method(&granularity_obj, "toRustString")?;
            DocumentGranularity::try_from(value.as_str()).map_err(Error::from)
        },
    )
}

/// Scanner options passed from JNI - shared between blocking and async scanners
pub(crate) struct ScannerOptions<'a> {
    pub fragment_ids_obj: JObject<'a>,
    pub fragment_slices_obj: JObject<'a>,
    pub row_filters_obj: JObject<'a>,
    pub index_segments_obj: JObject<'a>,
    pub columns_obj: JObject<'a>,
    pub substrait_filter_obj: JObject<'a>,
    pub filter_obj: JObject<'a>,
    pub batch_size_obj: JObject<'a>,
    pub batch_size_bytes_obj: JObject<'a>,
    pub io_buffer_size_obj: JObject<'a>,
    pub limit_obj: JObject<'a>,
    pub offset_obj: JObject<'a>,
    pub query_obj: JObject<'a>,
    pub fts_query_obj: JObject<'a>,
    pub fts_index_name_obj: JObject<'a>,
    pub prefilter: jboolean,
    pub with_row_id: jboolean,
    pub with_row_address: jboolean,
    pub batch_readahead_obj: JObject<'a>,
    pub fragment_readahead_obj: JObject<'a>,
    pub scan_in_order: jboolean,
    pub late_materialization_obj: JObject<'a>,
    pub column_orderings: JObject<'a>,
    pub use_scalar_index: jboolean,
    pub scalar_index_policy: JString<'a>,
    pub ignored_scalar_indices_obj: JObject<'a>,
    pub ordered_index: JString<'a>,
    pub fast_search: jboolean,
    pub substrait_aggregate_obj: JObject<'a>,
    pub include_deleted_rows: jboolean,
    pub strict_batch_size: jboolean,
    pub disable_scoring_autoprojection: jboolean,
}

fn parse_fragment_slices(
    env: &mut JNIEnv<'_>,
    fragment_slices_obj: &JObject<'_>,
) -> Result<Option<Vec<FragmentSlice>>> {
    env.get_list_opt(fragment_slices_obj, |env, java_slice| {
        if java_slice.is_null() {
            return Err(Error::input_error(
                "fragmentSlices must not contain null".to_string(),
            ));
        }
        let fragment_id = env
            .call_method(java_slice, "getFragmentId", "()I", &[])?
            .i()?;
        let row_offset = env
            .call_method(java_slice, "getRowOffset", "()J", &[])?
            .j()?;
        let row_count = env
            .call_method(java_slice, "getRowCount", "()J", &[])?
            .j()?;
        Ok(FragmentSlice {
            // Java ints carry u32 fragment IDs by bit pattern.
            fragment_id: fragment_id as u32,
            row_offset: u64::try_from(row_offset).map_err(|_| {
                Error::input_error(format!("rowOffset must be non-negative, got {row_offset}"))
            })?,
            row_count: u64::try_from(row_count).map_err(|_| {
                Error::input_error(format!("rowCount must be non-negative, got {row_count}"))
            })?,
        })
    })
}

fn read_row_filter(
    env: &mut JNIEnv<'_>,
    filters: &JObject<'_>,
    field: &str,
) -> Result<Option<Vec<u8>>> {
    let bytes = env.get_field(filters, field, "[B")?.l()?;
    if bytes.is_null() {
        return Ok(None);
    }
    Ok(Some(env.convert_byte_array(JByteArray::from(bytes))?))
}

pub(crate) fn read_column_orderings(
    env: &mut JNIEnv,
    orderings: &JObject,
) -> Result<Vec<ColumnOrdering>> {
    let list = env.get_list(orderings)?;
    let mut keys = Vec::with_capacity(list.size(env)? as usize);
    let mut iter = list.iter(env)?;
    while let Some(key) = iter.next(env)? {
        keys.push(ColumnOrdering {
            column_name: env.get_string_from_method(&key, "getColumnName")?,
            nulls_first: env.get_boolean_from_method(&key, "isNullFirst")?,
            ascending: env.get_boolean_from_method(&key, "isAscending")?,
        });
    }
    Ok(keys)
}

pub(crate) fn get_ordered_index_mode(env: &mut JNIEnv, name: &JString) -> Result<OrderedIndexMode> {
    let name: String = env.get_string(name)?.into();
    Ok(name.parse()?)
}

/// Build a scanner with options applied - shared by blocking and async scanners
pub(crate) fn build_scanner_with_options<'a>(
    env: &mut JNIEnv<'a>,
    dataset: &lance::Dataset,
    options: ScannerOptions<'a>,
) -> Result<Scanner> {
    let mut scanner = dataset.scan();

    // handle fragment_ids
    let fragment_ids_opt = env.get_ints_opt(&options.fragment_ids_obj)?;
    if let Some(fragment_ids) = fragment_ids_opt.as_ref() {
        // Java ints carry u32 fragment IDs by bit pattern; IDs at or above
        // 2^31 arrive as negative values.
        let ids: Vec<u64> = fragment_ids
            .iter()
            .map(|&id| u64::from(id as u32))
            .collect();
        let mut fragments = Vec::with_capacity(ids.len());
        for (fragment_id, fragment) in ids.iter().zip(block_on(dataset.load_fragments(&ids))?) {
            let Some(fragment) = fragment else {
                return Err(Error::input_error(format!(
                    "Fragment {fragment_id} not found"
                )));
            };
            fragments.push(fragment.into_owned());
        }
        scanner.with_fragments(fragments);
    }

    let fragment_slices = parse_fragment_slices(env, &options.fragment_slices_obj)?;
    let filters = &options.row_filters_obj;
    let physical_row_addresses = read_row_filter(env, filters, "physicalRowAddresses")?;
    if fragment_slices.is_some() && physical_row_addresses.is_some() {
        return Err(Error::input_error(
            "Cannot set both fragmentSlices and physicalRowAddresses".to_string(),
        ));
    }
    if let Some(slices) = fragment_slices {
        block_on(scanner.with_fragment_slices(&slices))?;
    }
    if let Some(bytes) = physical_row_addresses {
        let rows = RowAddrTreeMap::deserialize_from(bytes.as_slice()).map_err(|e| {
            Error::input_error(format!("Failed to deserialize physicalRowAddresses: {e}"))
        })?;
        scanner.with_physical_row_addr_prefilter(rows);
    }
    let allow = read_row_filter(env, filters, "rowIdAllowlist")?;
    let block = read_row_filter(env, filters, "rowIdBlocklist")?;
    if let Some(mask) = RowAddrMask::from_serialized_parts(allow.as_deref(), block.as_deref())? {
        scanner.with_row_id_prefilter(mask);
    }

    env.get_optional(&options.index_segments_obj, |env, java_segments| {
        let index_segments: Vec<Uuid> =
            import_vec_to_rust(env, &java_segments, |env, obj| obj.extract_object(env))?;
        scanner.with_index_segments(index_segments)?;
        Ok(())
    })?;

    let columns_opt = env.get_strings_opt(&options.columns_obj)?;
    if let Some(columns) = columns_opt {
        scanner.project(&columns)?;
    };

    let substrait_opt = env.get_bytes_opt(&options.substrait_filter_obj)?;
    if let Some(substrait) = substrait_opt {
        block_on(async { scanner.filter_substrait(substrait) })?;
    }

    let filter_opt = env.get_string_opt(&options.filter_obj)?;
    if let Some(filter) = filter_opt {
        scanner.filter(filter.as_str())?;
    }

    let batch_size_opt = env.get_long_opt(&options.batch_size_obj)?;
    if let Some(batch_size) = batch_size_opt {
        scanner.batch_size(batch_size as usize);
    }

    let batch_size_bytes_opt = env.get_long_opt(&options.batch_size_bytes_obj)?;
    if let Some(batch_size_bytes) = batch_size_bytes_opt {
        let batch_size_bytes = u64::try_from(batch_size_bytes).map_err(|_| {
            Error::input_error(format!(
                "batchSizeBytes must be non-negative, got {batch_size_bytes}"
            ))
        })?;
        scanner.batch_size_bytes(batch_size_bytes);
    }

    let io_buffer_size_opt = env.get_long_opt(&options.io_buffer_size_obj)?;
    if let Some(io_buffer_size) = io_buffer_size_opt {
        let io_buffer_size = u64::try_from(io_buffer_size).map_err(|_| {
            Error::input_error(format!(
                "ioBufferSize must be non-negative, got {io_buffer_size}"
            ))
        })?;
        scanner.io_buffer_size(io_buffer_size);
    }

    let limit_opt = env.get_long_opt(&options.limit_obj)?;
    let offset_opt = env.get_long_opt(&options.offset_obj)?;
    scanner
        .limit(limit_opt, offset_opt)
        .map_err(|err| Error::input_error(err.to_string()))?;

    if options.with_row_id == JNI_TRUE {
        scanner.with_row_id();
    }

    if options.with_row_address == JNI_TRUE {
        scanner.with_row_address();
    }

    if options.prefilter == JNI_TRUE {
        scanner.prefilter(true);
    }

    scanner.use_scalar_index(options.use_scalar_index == JNI_TRUE);
    let policy: String = env.get_string(&options.scalar_index_policy)?.into();
    scanner.scalar_index_policy(policy.parse()?);
    if let Some(ignored_scalar_indices) =
        env.get_strings_opt(&options.ignored_scalar_indices_obj)?
    {
        scanner.with_ignored_scalar_indices(ignored_scalar_indices);
    }
    scanner.ordered_index(get_ordered_index_mode(env, &options.ordered_index)?);

    env.get_optional(&options.query_obj, |env, java_obj| {
        // Set column and key for nearest search
        let column = env.get_string_from_method(&java_obj, "getColumn")?;
        let key_array = env.get_vec_f32_from_method(&java_obj, "getKey")?;
        let key = Float32Array::from(key_array);
        let k = env.get_int_as_usize_from_method(&java_obj, "getK")?;
        let query_vector_dim = env
            .call_method(&java_obj, "getQueryVectorDim", "()I", &[])?
            .i()?;
        if query_vector_dim > 0 {
            // The core interprets a list-shaped query against a multivector column as ONE
            // multivector query (no `query_index`), which would silently break the
            // `setKeys` batch contract, so reject it here.
            if let Some(field) = dataset.schema().field(&column)
                && matches!(
                    field.data_type(),
                    DataType::List(_) | DataType::LargeList(_)
                )
            {
                return Err(Error::input_error(format!(
                    "Batch vector search (setKeys) is not supported on multivector column '{}' \
                     of type {:?}",
                    column,
                    field.data_type()
                )));
            }
            // Batch nearest-neighbor search: the flat buffer packs multiple query
            // vectors of `query_vector_dim` values each. Wrapping it in a FixedSizeList
            // makes the core scanner run a shared partition scan across the batch and
            // emit a `query_index` column tagging each result row with its query.
            let batch_keys = FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                query_vector_dim,
                Arc::new(key) as ArrayRef,
                None,
            )
            .map_err(|e| {
                Error::input_error(format!(
                    "Failed to construct FixedSizeListArray for batch query: {e}"
                ))
            })?;
            scanner
                .nearest(&column, &batch_keys, k)
                .map_err(|err| Error::input_error(err.to_string()))?;
        } else {
            scanner
                .nearest(&column, &key, k)
                .map_err(|err| Error::input_error(err.to_string()))?;
        }

        let lower_bound =
            env.get_optional_from_method(&java_obj, "getLowerBound", |env, value| {
                env.get_f32_from_method(&value, "floatValue")
            })?;
        let upper_bound =
            env.get_optional_from_method(&java_obj, "getUpperBound", |env, value| {
                env.get_f32_from_method(&value, "floatValue")
            })?;
        scanner.distance_range(lower_bound, upper_bound);

        let minimum_nprobes = env.get_int_as_usize_from_method(&java_obj, "getMinimumNprobes")?;
        scanner.minimum_nprobes(minimum_nprobes);

        let maximum_nprobes = env.get_optional_usize_from_method(&java_obj, "getMaximumNprobes")?;
        if let Some(maximum_nprobes) = maximum_nprobes {
            scanner.maximum_nprobes(maximum_nprobes);
        }

        let search_effort = env
            .call_method(&java_obj, "getSearchEffort", "()D", &[])?
            .d()?;
        scanner.search_effort(search_effort)?;

        if let Some(ef) = env.get_optional_usize_from_method(&java_obj, "getEf")? {
            scanner.ef(ef);
        }

        if let Some(refine_factor) =
            env.get_optional_u32_from_method(&java_obj, "getRefineFactor")?
        {
            scanner.refine(refine_factor);
        }

        if let Some(factor) =
            env.get_optional_u32_from_method(&java_obj, "getQuantizedRefineFactor")?
        {
            scanner.quantized_refine(factor);
        }

        if let Some(distance_type_str) =
            env.get_optional_string_from_method(&java_obj, "getDistanceTypeString")?
        {
            let distance_type = DistanceType::try_from(distance_type_str.as_str())?;
            scanner.distance_metric(distance_type);
        }

        let use_index = env.get_boolean_from_method(&java_obj, "isUseIndex")?;
        scanner.use_index(use_index);

        let query_parallelism = env
            .call_method(&java_obj, "getQueryParallelism", "()I", &[])?
            .i()?;
        scanner.query_parallelism(query_parallelism);

        let approx_mode_str = env.get_string_from_method(&java_obj, "getApproxModeString")?;
        scanner.approx_mode(parse_approx_mode(&approx_mode_str)?);
        Ok(())
    })?;

    env.get_optional(&options.fts_query_obj, |env, java_obj| {
        let fts_query = build_full_text_search_query(env, java_obj)?;
        let full_text_query = FullTextSearchQuery::new_query(fts_query);
        scanner.full_text_search(full_text_query)?;
        Ok(())
    })?;

    if let Some(index_name) = env.get_string_opt(&options.fts_index_name_obj)? {
        scanner.with_fts_index_name(index_name)?;
    }

    if options.fast_search == JNI_TRUE {
        scanner.fast_search();
    }

    if let Some(batch_readahead) = env.get_int_opt(&options.batch_readahead_obj)? {
        scanner.batch_readahead(batch_readahead as usize);
    }

    let fragment_readahead_opt = env.get_int_opt(&options.fragment_readahead_obj)?;
    if let Some(fragment_readahead) = fragment_readahead_opt {
        let fragment_readahead = usize::try_from(fragment_readahead).map_err(|_| {
            Error::input_error(format!(
                "fragmentReadahead must be greater than 0, got {fragment_readahead}"
            ))
        })?;
        if fragment_readahead == 0 {
            return Err(Error::input_error(
                "fragmentReadahead must be greater than 0, got 0".to_string(),
            ));
        }
        scanner.fragment_readahead(fragment_readahead);
    }

    scanner.scan_in_order(options.scan_in_order == JNI_TRUE);

    env.get_optional(&options.late_materialization_obj, |env, java_obj| {
        let style_name = env.get_string_from_method(&java_obj, "toRustString")?;
        let style = match style_name.as_str() {
            "heuristic" => MaterializationStyle::Heuristic,
            "all_late" => MaterializationStyle::AllLate,
            "all_early" => MaterializationStyle::AllEarly,
            "all_early_except" => {
                let columns: Vec<String> =
                    import_vec_from_method(env, &java_obj, "getColumns", |env, elem| {
                        let jstr = JString::from(elem);
                        Ok(env.get_string(&jstr)?.into())
                    })?;
                MaterializationStyle::all_early_except(&columns, dataset.schema())?
            }
            other => {
                return Err(Error::input_error(format!(
                    "Unsupported materialization style: {other}"
                )));
            }
        };
        scanner.materialization_style(style);
        Ok(())
    })?;

    env.get_optional(&options.column_orderings, |env, java_obj| {
        scanner.order_by(Some(read_column_orderings(env, &java_obj)?))?;
        Ok(())
    })?;

    let substrait_aggregate_opt = env.get_bytes_opt(&options.substrait_aggregate_obj)?;
    if let Some(substrait_aggregate) = substrait_aggregate_opt {
        scanner.aggregate(AggregateExpr::substrait(substrait_aggregate))?;
    }

    if options.include_deleted_rows == JNI_TRUE {
        scanner.include_deleted_rows();
    }

    scanner.strict_batch_size(options.strict_batch_size == JNI_TRUE);

    if options.disable_scoring_autoprojection == JNI_TRUE {
        scanner.disable_scoring_autoprojection();
    }

    Ok(scanner)
}

///////////////////
// Write Methods //
///////////////////
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_createScanner<'local>(
    mut env: JNIEnv<'local>,
    _reader: JObject<'local>,
    jdataset: JObject<'local>,
    fragment_ids_obj: JObject<'local>,    // Optional<List<Integer>>
    fragment_slices_obj: JObject<'local>, // Optional<List<FragmentSlice>>
    row_filters_obj: JObject<'local>,     // ScanOptions.RowFilters
    index_segments_obj: JObject<'local>,  // Optional<List<UUID>>
    columns_obj: JObject<'local>,         // Optional<List<String>>
    substrait_filter_obj: JObject<'local>, // Optional<ByteBuffer>
    filter_obj: JObject<'local>,          // Optional<String>
    batch_size_obj: JObject<'local>,      // Optional<Long>
    batch_size_bytes_obj: JObject<'local>, // Optional<Long>
    io_buffer_size_obj: JObject<'local>,  // Optional<Long>
    limit_obj: JObject<'local>,           // Optional<Integer>
    offset_obj: JObject<'local>,          // Optional<Integer>
    query_obj: JObject<'local>,           // Optional<Query>
    fts_query_obj: JObject<'local>,       // Optional<FullTextQuery>
    fts_index_name_obj: JObject<'local>,  // Optional<String>
    prefilter: jboolean,                  // boolean
    with_row_id: jboolean,                // boolean
    with_row_address: jboolean,           // boolean
    batch_readahead_obj: JObject<'local>, // Optional<Integer>
    fragment_readahead_obj: JObject<'local>, // Optional<Integer>
    scan_in_order: jboolean,              // boolean
    late_materialization_obj: JObject<'local>, // Optional<MaterializationStyle>
    column_orderings: JObject<'local>,    // Optional<List<ColumnOrdering>>
    use_scalar_index: jboolean,           // boolean
    scalar_index_policy: JString<'local>,
    ignored_scalar_indices_obj: JObject<'local>, // Optional<List<String>>
    ordered_index: JString<'local>,              // String
    fast_search: jboolean,                       // boolean
    substrait_aggregate_obj: JObject<'local>,    // Optional<ByteBuffer>
    collect_stats: jboolean,                     // boolean
    include_deleted_rows: jboolean,              // boolean
    strict_batch_size: jboolean,                 // boolean
    disable_scoring_autoprojection: jboolean,    // boolean
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_create_scanner(
            &mut env,
            jdataset,
            fragment_ids_obj,
            fragment_slices_obj,
            row_filters_obj,
            index_segments_obj,
            columns_obj,
            substrait_filter_obj,
            filter_obj,
            batch_size_obj,
            batch_size_bytes_obj,
            io_buffer_size_obj,
            limit_obj,
            offset_obj,
            query_obj,
            fts_query_obj,
            fts_index_name_obj,
            prefilter,
            with_row_id,
            with_row_address,
            batch_readahead_obj,
            fragment_readahead_obj,
            scan_in_order,
            late_materialization_obj,
            column_orderings,
            use_scalar_index,
            scalar_index_policy,
            ignored_scalar_indices_obj,
            ordered_index,
            fast_search,
            substrait_aggregate_obj,
            collect_stats,
            include_deleted_rows,
            strict_batch_size,
            disable_scoring_autoprojection,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_create_scanner<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject<'local>,
    fragment_ids_obj: JObject<'local>,
    fragment_slices_obj: JObject<'local>,
    row_filters_obj: JObject<'local>,
    index_segments_obj: JObject<'local>,
    columns_obj: JObject<'local>,
    substrait_filter_obj: JObject<'local>,
    filter_obj: JObject<'local>,
    batch_size_obj: JObject<'local>,
    batch_size_bytes_obj: JObject<'local>,
    io_buffer_size_obj: JObject<'local>,
    limit_obj: JObject<'local>,
    offset_obj: JObject<'local>,
    query_obj: JObject<'local>,
    fts_query_obj: JObject<'local>,
    fts_index_name_obj: JObject<'local>,
    prefilter: jboolean,
    with_row_id: jboolean,
    with_row_address: jboolean,
    batch_readahead_obj: JObject<'local>,
    fragment_readahead_obj: JObject<'local>,
    scan_in_order: jboolean,
    late_materialization_obj: JObject<'local>,
    column_orderings: JObject<'local>,
    use_scalar_index: jboolean,
    scalar_index_policy: JString<'local>,
    ignored_scalar_indices_obj: JObject<'local>,
    ordered_index: JString<'local>,
    fast_search: jboolean,
    substrait_aggregate_obj: JObject<'local>,
    collect_stats: jboolean,
    include_deleted_rows: jboolean,
    strict_batch_size: jboolean,
    disable_scoring_autoprojection: jboolean,
) -> Result<JObject<'local>> {
    let dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
    let dataset = dataset_guard.inner.clone();
    drop(dataset_guard);

    let options = ScannerOptions {
        fragment_ids_obj,
        fragment_slices_obj,
        row_filters_obj,
        index_segments_obj,
        columns_obj,
        substrait_filter_obj,
        filter_obj,
        batch_size_obj,
        batch_size_bytes_obj,
        io_buffer_size_obj,
        limit_obj,
        offset_obj,
        query_obj,
        fts_query_obj,
        fts_index_name_obj,
        prefilter,
        with_row_id,
        with_row_address,
        batch_readahead_obj,
        fragment_readahead_obj,
        scan_in_order,
        late_materialization_obj,
        column_orderings,
        use_scalar_index,
        scalar_index_policy,
        ignored_scalar_indices_obj,
        ordered_index,
        fast_search,
        substrait_aggregate_obj,
        include_deleted_rows,
        strict_batch_size,
        disable_scoring_autoprojection,
    };

    let scanner = build_scanner_with_options(env, &dataset, options)?;

    let scanner = BlockingScanner::create(scanner, collect_stats == JNI_TRUE);
    scanner.into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_releaseNativeScanner(
    mut env: JNIEnv,
    j_scanner: JObject,
) {
    ok_or_throw_without_return!(env, inner_release_native_scanner(&mut env, j_scanner));
}

fn inner_release_native_scanner(env: &mut JNIEnv, j_scanner: JObject) -> Result<()> {
    let _: BlockingScanner = unsafe { env.take_rust_field(j_scanner, NATIVE_SCANNER) }?;
    Ok(())
}

impl IntoJava for BlockingScanner {
    fn into_java<'local>(self, env: &mut JNIEnv<'local>) -> Result<JObject<'local>> {
        attach_native_scanner(env, self)
    }
}

fn attach_native_scanner<'local>(
    env: &mut JNIEnv<'local>,
    scanner: BlockingScanner,
) -> Result<JObject<'local>> {
    let j_scanner = create_java_scanner_object(env)?;
    // This block sets a native Rust object (scanner) as a field in the Java object (j_scanner).
    // Caution: This creates a potential for memory leaks. The Rust object (scanner) is not
    // automatically garbage-collected by Java, and its memory will not be freed unless
    // explicitly handled.
    //
    // To prevent memory leaks, ensure the following:
    // 1. The Java object (`j_scanner`) should implement the `java.io.Closeable` interface.
    // 2. Users of this Java object should be instructed to always use it within a try-with-resources
    //    statement (or manually call the `close()` method) to ensure that `self.close()` is invoked.
    unsafe { env.set_rust_field(&j_scanner, NATIVE_SCANNER, scanner) }?;
    Ok(j_scanner)
}

fn create_java_scanner_object<'a>(env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
    let res = env.new_object("org/lance/ipc/LanceScanner", "()V", &[])?;
    Ok(res)
}

//////////////////
// Read Methods //
//////////////////
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_openStream(
    mut env: JNIEnv,
    j_scanner: JObject,
    stream_addr: jlong,
) {
    ok_or_throw_without_return!(env, inner_open_stream(&mut env, j_scanner, stream_addr));
}

fn inner_open_stream(env: &mut JNIEnv, j_scanner: JObject, stream_addr: jlong) -> Result<()> {
    check_output_stream(stream_addr)?;
    let scanner = scanner_ref(env, j_scanner)?;
    export_stream(scanner.open_stream()?, stream_addr)
}

const NATIVE_METADATA: &str = "nativeMetadataHandle";

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_ScanResult_nativeOpen(
    mut env: JNIEnv,
    obj: JObject,
    j_scanner: JObject,
    stream_addr: jlong,
    up_to: jlong,
) {
    let result = catch_panic("opening scan with total hits", || {
        check_output_stream(stream_addr)?;
        let scanner = scanner_ref(&mut env, j_scanner)?;
        // The no-argument overload requests an exact count with zero. Explicit caps are positive.
        let cap = u64::try_from(up_to)
            .map_err(|_| Error::input_error(format!("upTo must be positive, got {up_to}")))?;
        let mode = NonZeroU64::new(cap).map_or(TrackTotalHits::Exact, TrackTotalHits::UpTo);
        scanner.reset_stats();
        let request = MetadataRequest::new().track_total_hits(mode);
        let stream =
            block_on(scanner.inner.try_into_stream_with_metadata(request)).map_err(|error| {
                match error {
                    MetadataExecutionError::UnsupportedMetadata(reason) => {
                        Error::unsupported_error(reason)
                    }
                    MetadataExecutionError::Execution(source) => Error::from(source),
                    other => Error::runtime_error(other.to_string()),
                }
            })?;
        // SAFETY: ScanResult owns this handle and releases it on close or failed initialization.
        unsafe { env.set_rust_field(obj, NATIVE_METADATA, stream.metadata_handle()) }?;
        export_stream(stream, stream_addr)
    });
    ok_or_throw_without_return!(env, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_ScanResult_nativeGetTotalHits<'local>(
    mut env: JNIEnv<'local>,
    obj: JObject<'local>,
) -> JObject<'local> {
    let result = catch_panic("reading total hits", || {
        let hits = {
            // SAFETY: ScanResult synchronizes access and close on the same monitor.
            let handle =
                unsafe { env.get_rust_field::<_, _, MetadataHandle>(obj, NATIVE_METADATA) }?;
            handle
                .metadata()
                .map_err(|e| Error::new(e.to_string(), JavaExceptionClass::IllegalStateException))?
                .total_hits
                .ok_or_else(|| Error::runtime_error("Missing requested total hits".into()))?
        };
        let value = jlong::try_from(hits.value).map_err(|_| {
            Error::runtime_error(format!(
                "Total hits {} exceeds Java's long range",
                hits.value
            ))
        })?;
        let relation = env.new_string(hits.relation.as_str())?;
        Ok(env.new_object(
            "org/lance/ipc/TotalHits",
            "(JLjava/lang/String;)V",
            &[value.into(), (&relation).into()],
        )?)
    });
    ok_or_throw_with_return!(env, result, JObject::null())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_ScanResult_nativeClose(mut env: JNIEnv, obj: JObject) {
    // SAFETY: the Java monitor serializes close with access. Taking the field clears it.
    let result: Result<MetadataHandle> =
        unsafe { env.take_rust_field(obj, NATIVE_METADATA) }.map_err(Into::into);
    ok_or_throw_without_return!(env, result);
}

fn check_output_stream(stream_addr: jlong) -> Result<()> {
    if stream_addr == 0 {
        return Err(Error::input_error(
            "ArrowArrayStream address must not be null".to_string(),
        ));
    }

    // Reject a stream that already holds a producer. We write the C struct in place below with
    // `ptr::write_unaligned`, which does not run any destructor on the previous contents. If the
    // caller passed a stream whose `release` callback is already set (e.g. it was populated by an
    // earlier export and not yet released), overwriting it would drop that callback and leak the
    // first producer's resources. A freshly-allocated `ArrowArrayStream` has a null `release`, per
    // the Arrow C Data Interface, so requiring `release == None` is the contract for "empty".
    //
    // The struct is allocated by Arrow Java inside an ArrowBuf and is not guaranteed to be aligned
    // (hence `write_unaligned` below), so we must not form a reference to it. We read only the
    // `release` field through an unaligned read: `addr_of!` computes the field address without
    // creating an intermediate, possibly-unaligned reference, and the field is an `Option<fn>`
    // which is `Copy` with no destructor, so reading a copy of it leaves the caller's stream
    // untouched.
    let release_is_set = unsafe {
        let stream_ptr = stream_addr as *const FFI_ArrowArrayStream;
        let release = std::ptr::read_unaligned(std::ptr::addr_of!((*stream_ptr).release));
        release.is_some()
    };
    if release_is_set {
        return Err(Error::input_error(
            "ArrowArrayStream is already populated; exporting into it would leak the existing \
             producer. Pass a freshly-allocated, empty stream."
                .to_string(),
        ));
    }

    Ok(())
}

fn export_stream(
    record_batch_stream: impl RecordBatchStream + Unpin + 'static,
    stream_addr: jlong,
) -> Result<()> {
    let ffi_stream = to_ffi_arrow_array_stream(
        widen_stream_for_java(record_batch_stream),
        RT.handle().clone(),
    )?;
    unsafe { std::ptr::write_unaligned(stream_addr as *mut FFI_ArrowArrayStream, ffi_stream) }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_importFfiSchema(
    mut env: JNIEnv,
    j_scanner: JObject,
    schema_addr: jlong,
) {
    ok_or_throw_without_return!(
        env,
        inner_import_ffi_schema(&mut env, j_scanner, schema_addr)
    );
}

fn inner_import_ffi_schema(env: &mut JNIEnv, j_scanner: JObject, schema_addr: jlong) -> Result<()> {
    let schema = {
        let scanner_guard =
            unsafe { env.get_rust_field::<_, _, BlockingScanner>(j_scanner, NATIVE_SCANNER) }?;
        scanner_guard.schema()?
    };
    export_schema(schema, schema_addr)
}

fn export_schema(schema: SchemaRef, schema_addr: jlong) -> Result<()> {
    // Schema and stream must expose the same decimal widths to Java.
    let schema = widened_schema(&schema).unwrap_or(schema);
    let ffi_schema = FFI_ArrowSchema::try_from(&*schema)?;
    unsafe { std::ptr::write_unaligned(schema_addr as *mut FFI_ArrowSchema, ffi_schema) }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativeCountRows(
    mut env: JNIEnv,
    j_scanner: JObject,
) -> jlong {
    ok_or_throw_with_return!(env, inner_count_rows(&mut env, j_scanner), -1) as jlong
}

fn inner_count_rows(env: &mut JNIEnv, j_scanner: JObject) -> Result<u64> {
    let scanner_guard =
        unsafe { env.get_rust_field::<_, _, BlockingScanner>(j_scanner, NATIVE_SCANNER) }?;
    scanner_guard.count_rows()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativePlanSplitsWithOptions<'local>(
    mut env: JNIEnv<'local>,
    j_scanner: JObject<'local>,
    options: JObject<'local>,
) -> JLongArray<'local> {
    ok_or_throw_with_return!(
        env,
        inner_plan_splits(&mut env, j_scanner, options),
        JLongArray::default()
    )
}

fn inner_plan_splits<'local>(
    env: &mut JNIEnv<'local>,
    j_scanner: JObject,
    options: JObject,
) -> Result<JLongArray<'local>> {
    let (options, policy) = split_options(env, &options)?;
    let scanner = scanner_ref(env, j_scanner)?;
    let splits = block_on(scanner.inner.plan_splits_by_index(&options, &policy))?;
    pack_splits(env, &splits)
}

fn scanner_ref(env: &mut JNIEnv, j_scanner: JObject) -> Result<BlockingScanner> {
    // SAFETY: the Java scanner holds its read lock and has checked the handle.
    // Drop the field guard before running the scan or calling back into Java.
    let scanner =
        unsafe { env.get_rust_field::<_, _, BlockingScanner>(j_scanner, NATIVE_SCANNER) }?;
    Ok(scanner.clone())
}

fn split_options(env: &mut JNIEnv, options: &JObject) -> Result<(SplitOptions, IndexSplitPolicy)> {
    let mut cap = |name: &str, getter: &str| -> Result<Option<u64>> {
        env.get_optional_i64_from_method(options, getter)?
            .map(|value| {
                u64::try_from(value).map_err(|_| {
                    Error::input_error(format!(
                        "cannot plan splits with {name}={value}; a cap must be positive"
                    ))
                })
            })
            .transpose()
    };
    let limits = SplitOptions {
        max_rows: cap("maxRows", "getMaxRows")?,
        max_bytes: cap("maxBytes", "getMaxBytes")?,
    };
    let mut policy = IndexSplitPolicy::default();
    if let Some(limit) = cap("indexedMaxFragments", "getIndexedMaxFragments")? {
        policy = policy.with_indexed_max_fragments(limit);
    }
    if let Some(limit) = cap("unindexedMaxFragments", "getUnindexedMaxFragments")? {
        policy = policy.with_unindexed_max_fragments(limit);
    }
    if let Some(limit) = cap("unindexedMaxRows", "getUnindexedMaxRows")? {
        policy = policy.with_unindexed_max_rows(limit);
    }
    if let Some(limit) = cap("unindexedMaxBytes", "getUnindexedMaxBytes")? {
        policy = policy.with_unindexed_max_bytes(limit);
    }
    Ok((limits, policy))
}

/// Each split crosses as its slice count followed by one (fragment ID, row
/// offset, row count) triple per slice, so a plan of many slices costs one
/// JNI call.
fn pack_splits<'local>(
    env: &mut JNIEnv<'local>,
    splits: &[Vec<FragmentSlice>],
) -> Result<JLongArray<'local>> {
    let slice_count: usize = splits.iter().map(Vec::len).sum();
    let len = slice_count
        .checked_mul(3)
        .and_then(|len| len.checked_add(splits.len()))
        .and_then(|len| i32::try_from(len).ok())
        .ok_or_else(|| {
            Error::runtime_error(format!(
                "A plan of {} splits holding {slice_count} fragment slices exceeds the Java \
                 array limit of {}",
                splits.len(),
                i32::MAX
            ))
        })?;
    let mut plan = Vec::with_capacity(len as usize);
    for split in splits {
        plan.push(split.len() as i64);
        for slice in split {
            // Offsets and counts stay within a fragment's u32 row address space.
            plan.extend([
                i64::from(slice.fragment_id),
                slice.row_offset as i64,
                slice.row_count as i64,
            ]);
        }
    }
    let array = env.new_long_array(len)?;
    env.set_long_array_region(&array, 0, &plan)?;
    Ok(array)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativePlanAggregateSplitsWithOptions<
    'local,
>(
    mut env: JNIEnv<'local>,
    j_scanner: JObject<'local>,
    allocator: JObject<'local>,
    options: JObject<'local>,
) -> JObject<'local> {
    let result = (|| -> Result<_> {
        let (options, policy) = split_options(&mut env, &options)?;
        let scanner = scanner_ref(&mut env, j_scanner)?;
        // Coordinator work must not overwrite the last worker's scan statistics.
        let mut planner = scanner.inner;
        if scanner.stats.is_some() {
            Arc::make_mut(&mut planner).scan_stats_callback(Arc::new(|_| {}));
        }
        let plan = block_on(planner.plan_aggregate_splits_by_index(&options, &policy))?;
        let assignments = pack_splits(&mut env, plan.splits())?;
        let obj = env.new_object(
            "org/lance/ipc/AggregateSplitPlan",
            "(Lorg/apache/arrow/memory/BufferAllocator;[J)V",
            &[(&allocator).into(), (&assignments).into()],
        )?;
        // SAFETY: publish the handle only after Java has decoded all assignments.
        // AggregateSplitPlan.close takes the same type exactly once.
        unsafe { env.set_rust_field(&obj, NATIVE_PLAN, Arc::new(plan)) }?;
        Ok(obj)
    })();
    ok_or_throw_with_return!(env, result, JObject::null())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativeExecuteAggregateSplit(
    mut env: JNIEnv,
    j_scanner: JObject,
    j_split: JObject,
    stream_addr: jlong,
) {
    let result = (|| -> Result<()> {
        check_output_stream(stream_addr)?;
        let split = parse_fragment_slices(&mut env, &j_split)?
            .ok_or_else(|| Error::input_error("split is required".into()))?;
        let scanner = scanner_ref(&mut env, j_scanner)?;
        scanner.reset_stats();
        let stream = block_on(scanner.inner.execute_aggregate_split(&split))?;
        export_stream(stream, stream_addr)
    })();
    ok_or_throw_without_return!(env, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeSerializePartialState(
    mut env: JNIEnv,
    java_dataset: JObject,
    j_slices: JObject,
) -> jbyteArray {
    let result = (|| -> Result<jbyteArray> {
        let slices = parse_fragment_slices(&mut env, &j_slices)?
            .ok_or_else(|| Error::input_error("slices is required".into()))?;
        let dataset = clone_dataset(&mut env, &java_dataset)?;
        let state = dataset.inner.serialize_partial_state(&slices)?;
        Ok(env.byte_array_from_slice(&state)?.into_raw())
    })();
    ok_or_throw_with_return!(env, result, std::ptr::null_mut())
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativeScanPartialState(
    mut env: JNIEnv,
    _class: JClass,
    uri: JString,
    state: JByteArray,
    columns: JObject,           // List<String>
    filter: JObject,            // Optional<String>
    storage_options: JObject,   // Map<String, String>
    base_store_params: JObject, // Map<String, Map<String, String>>
    session: JObject,           // Session, null for none
    options: JObject,           // PartialScanOptions
    stream_addr: jlong,
) {
    let result = (|| -> Result<()> {
        check_output_stream(stream_addr)?;
        let uri: String = env.get_string(&uri)?.into();
        let state = env.convert_byte_array(&state)?;
        let columns = env.get_strings(&columns)?;
        let filter = env.get_string_opt(&filter)?;
        let storage_options = extract_storage_options(&mut env, &storage_options)?;
        let mut builder = DatasetBuilder::from_uri(&uri);
        if !storage_options.is_empty() {
            builder = builder.with_storage_options(storage_options);
        }
        for (base_path, store_params) in extract_base_store_params(&mut env, &base_store_params)? {
            builder = builder.with_base_store_params(base_path, store_params);
        }
        if let Some(session) = session_from_java(&mut env, &session)? {
            builder = builder.with_session(session);
        }
        let options = partial_scan_options(&mut env, &options)?;
        let stream = block_on(scan_partial_state_with_options(
            builder,
            &state,
            &columns,
            filter.as_deref(),
            &options,
        ))
        .map_err(|error| match error.find_root() {
            // The core reports a protobuf error in the embedded manifest as an IO error.
            lance::Error::IO { source, .. } if source.is::<prost::DecodeError>() => {
                Error::input_error(error.to_string())
            }
            _ => Error::from(error),
        })?;
        export_stream(stream, stream_addr)
    })();
    ok_or_throw_without_return!(env, result);
}

fn partial_scan_options(env: &mut JNIEnv, options: &JObject) -> Result<PartialScanOptions> {
    let late_materialization =
        env.get_optional_from_method(options, "getLateMaterialization", |env, style| {
            let style_name = env.get_string_from_method(&style, "toRustString")?;
            Ok(match style_name.as_str() {
                "heuristic" => None,
                "all_early" => Some(LateMaterialization::None),
                "all_late" => Some(LateMaterialization::All),
                "all_early_except" => Some(LateMaterialization::Columns(import_vec_from_method(
                    env,
                    &style,
                    "getColumns",
                    |env, column| Ok(env.get_string(&JString::from(column))?.into()),
                )?)),
                other => {
                    return Err(Error::input_error(format!(
                        "Unsupported materialization style: {other}"
                    )));
                }
            })
        })?;
    Ok(PartialScanOptions {
        batch_size: env.get_optional_long_from_method(options, "getBatchSize")?,
        batch_readahead: env.get_optional_usize_from_method(options, "getBatchReadahead")?,
        fragment_readahead: env.get_optional_usize_from_method(options, "getFragmentReadahead")?,
        io_buffer_size: env.get_optional_u64_from_method(options, "getIoBufferSize")?,
        late_materialization: late_materialization.flatten(),
        ..Default::default()
    })
}

const NATIVE_PLAN: &str = "nativePlanHandle";

fn aggregate_plan(env: &mut JNIEnv, obj: JObject) -> Result<Arc<AggregateSplitPlan>> {
    // SAFETY: the Java monitor or an active merge keeps this handle alive.
    let plan = unsafe { env.get_rust_field::<_, _, Arc<AggregateSplitPlan>>(obj, NATIVE_PLAN) }?;
    Ok(plan.clone())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_AggregateSplitPlan_nativePartialSchema(
    mut env: JNIEnv,
    obj: JObject,
    schema_addr: jlong,
) {
    let result = aggregate_plan(&mut env, obj)
        .and_then(|plan| export_schema(plan.partial_schema(), schema_addr));
    ok_or_throw_without_return!(env, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_AggregateSplitPlan_nativeMerge(
    mut env: JNIEnv,
    obj: JObject,
    input_addr: jlong,
    output_addr: jlong,
) {
    let result = (|| -> Result<()> {
        check_output_stream(output_addr)?;
        let plan = aggregate_plan(&mut env, obj)?;
        if input_addr == 0 {
            return Err(Error::input_error(
                "Missing aggregate split input stream".into(),
            ));
        }
        let ptr = input_addr as *mut FFI_ArrowArrayStream;
        // SAFETY: merge exports into a private ArrowBuf. Move its possibly
        // unaligned stream to Rust and clear Java's copy before any fallible step.
        let input = unsafe {
            let input = std::ptr::read_unaligned(ptr);
            std::ptr::write_unaligned(ptr, FFI_ArrowArrayStream::empty());
            input
        };
        let reader = ArrowArrayStreamReader::try_new(input).map_err(|err| {
            Error::io_error(format!("Cannot import aggregate split input: {err}"))
        })?;
        let partials = aggregate_input(reader, plan.partial_schema())?;
        let stream = block_on(async { plan.merge(reader_to_stream(partials)) })?;
        export_stream(stream, output_addr)
    })();
    ok_or_throw_without_return!(env, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_AggregateSplitPlan_nativeClose(
    mut env: JNIEnv,
    obj: JObject,
) {
    // SAFETY: Java serializes close and waits for merges to acquire their own state.
    let result: Result<Arc<AggregateSplitPlan>> =
        unsafe { env.take_rust_field(obj, NATIVE_PLAN) }.map_err(Into::into);
    ok_or_throw_without_return!(env, result);
}

const SCAN_STATS_CLASS: &str = "org/lance/ipc/ScanStats";
const SCAN_STATS_CONSTRUCTOR_SIG: &str = "(JJJJJJJJLjava/util/Map;Ljava/util/Map;)V";

fn export_usize_map<'a>(env: &mut JNIEnv<'a>, map: &HashMap<String, usize>) -> Result<JObject<'a>> {
    let hash_map = env.new_object("java/util/HashMap", "()V", &[])?;
    for (key, value) in map {
        let java_key: JObject = env.new_string(key)?.into();
        let java_value =
            env.new_object("java/lang/Long", "(J)V", &[JValueGen::Long(*value as i64)])?;
        env.call_method(
            &hash_map,
            "put",
            "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
            &[JValueGen::Object(&java_key), JValueGen::Object(&java_value)],
        )?;
    }
    Ok(hash_map)
}

impl IntoJava for &ExecutionSummaryCounts {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let all_counts = export_usize_map(env, &self.all_counts)?;
        let all_times = export_usize_map(env, &self.all_times)?;
        let obj = env.new_object(
            SCAN_STATS_CLASS,
            SCAN_STATS_CONSTRUCTOR_SIG,
            &[
                JValueGen::Long(self.iops as i64),
                JValueGen::Long(self.requests as i64),
                JValueGen::Long(self.bytes_read as i64),
                JValueGen::Long(self.indices_loaded as i64),
                JValueGen::Long(self.parts_loaded as i64),
                JValueGen::Long(self.index_comparisons as i64),
                JValueGen::Long(self.index_cache_hits() as i64),
                JValueGen::Long(self.index_cache_misses() as i64),
                JValueGen::Object(&all_counts),
                JValueGen::Object(&all_times),
            ],
        )?;
        Ok(obj)
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativeSerializeRowAddresses<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass,
    jaddresses: JLongArray,
) -> JByteArray<'local> {
    ok_or_throw_with_return!(
        env,
        inner_serialize_row_addresses(&mut env, jaddresses),
        JByteArray::default()
    )
}

fn inner_serialize_row_addresses<'local>(
    env: &mut JNIEnv<'local>,
    jaddresses: JLongArray,
) -> Result<JByteArray<'local>> {
    let len = env.get_array_length(&jaddresses)?;
    let mut addrs = vec![0_i64; len as usize];
    if len > 0 {
        env.get_long_array_region(&jaddresses, 0, &mut addrs)?;
    }
    let rows = RowAddrTreeMap::from_iter(addrs.into_iter().map(|addr| addr as u64));
    let size = rows.serialized_size();
    check_row_filter_size(size)?;
    let mut buf = Vec::with_capacity(size);
    rows.serialize_into(&mut buf)?;
    Ok(env.byte_array_from_slice(&buf)?)
}

// A sparse set can expand beyond a Java array even when the input long[] fits.
fn check_row_filter_size(size: usize) -> Result<()> {
    if size > jint::MAX as usize {
        return Err(Error::input_error(format!(
            "Serialized row filter size {size} exceeds the Java byte array limit of {} bytes",
            jint::MAX
        )));
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_ipc_LanceScanner_nativeGetStats<'local>(
    mut env: JNIEnv<'local>,
    j_scanner: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_stats(&mut env, j_scanner))
}

fn inner_get_stats<'local>(
    env: &mut JNIEnv<'local>,
    j_scanner: JObject<'local>,
) -> Result<JObject<'local>> {
    let stats = {
        let scanner_guard =
            unsafe { env.get_rust_field::<_, _, BlockingScanner>(j_scanner, NATIVE_SCANNER) }?;
        scanner_guard.get_stats()
    };

    match stats {
        Some(stats) => (&stats).into_java(env),
        None => Ok(JObject::null()),
    }
}

#[test]
fn row_filter_must_fit_in_a_java_byte_array() {
    let limit = jint::MAX as usize;
    assert!(check_row_filter_size(limit).is_ok());
    assert!(check_row_filter_size(limit + 1).is_err());
}
