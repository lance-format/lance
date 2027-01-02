// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow::array::{ArrayRef, FixedSizeListArray, Float32Array, Int8Array, UInt8Array};
use arrow::datatypes::{DataType, Field as ArrowField};
use lance::dataset::scanner::Scanner;
use lance::index::vector::utils::get_vector_type;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur, Operator, PhraseQuery,
};
use lance_linalg::distance::MetricType;
use lance_namespace::error::NamespaceError;
use lance_namespace::models::{
    AnalyzeTableQueryPlanRequest, QueryTableRequest, QueryTableRequestVector,
};

use super::DirectoryNamespace;

pub(super) fn query_request_for_analysis(
    request: AnalyzeTableQueryPlanRequest,
) -> QueryTableRequest {
    // List every field so model changes require an explicit mapping.
    let AnalyzeTableQueryPlanRequest {
        identity,
        context,
        id,
        branch,
        bypass_vector_index,
        columns,
        distance_type,
        ef,
        fast_search,
        filter,
        full_text_query,
        k,
        lower_bound,
        maximum_nprobes,
        minimum_nprobes,
        nprobes,
        offset,
        prefilter,
        refine_factor,
        upper_bound,
        vector,
        vector_column,
        version,
        with_row_id,
    } = request;

    QueryTableRequest {
        identity,
        context,
        id,
        branch,
        bypass_vector_index,
        columns,
        distance_type,
        ef,
        fast_search,
        filter,
        full_text_query,
        k,
        lower_bound,
        maximum_nprobes,
        minimum_nprobes,
        nprobes,
        offset,
        prefilter,
        refine_factor,
        upper_bound,
        vector,
        vector_column,
        version,
        with_row_id,
    }
}

fn apply_probe_bounds(
    scanner: &mut Scanner,
    nprobes: Option<i32>,
    minimum_nprobes: Option<i32>,
    maximum_nprobes: Option<i32>,
) -> Result<()> {
    let parse_probe_count = |name: &str, value: i32| {
        usize::try_from(value)
            .map_err(|_| Error::invalid_input(format!("{name} must be non-negative")))
    };

    let maximum_is_unbounded = maximum_nprobes == Some(0);
    if let Some(nprobes) = nprobes {
        let nprobes = parse_probe_count("nprobes", nprobes)?;
        if maximum_is_unbounded {
            scanner.minimum_nprobes(nprobes);
        } else {
            scanner.nprobes(nprobes);
        }
    }
    if let Some(minimum_nprobes) = minimum_nprobes {
        scanner.minimum_nprobes(parse_probe_count("minimum_nprobes", minimum_nprobes)?);
    }
    if let Some(maximum_nprobes) = maximum_nprobes {
        let maximum_nprobes = parse_probe_count("maximum_nprobes", maximum_nprobes)?;
        if maximum_nprobes != 0 {
            scanner.maximum_nprobes(maximum_nprobes);
        }
    }
    Ok(())
}

/// Convert `values`, which a request always carries as `f32`, to the integer element type of
/// the searched column. A value that type cannot hold exactly is an error.
fn integer_query_values<T: TryFrom<i32>>(
    values: &[f32],
    element_type: &DataType,
) -> std::result::Result<Vec<T>, String> {
    values
        .iter()
        .map(|&value| {
            // The cast saturates, and only for values that `T` cannot hold either.
            (value.fract() == 0.0)
                .then_some(value as i32)
                .and_then(|value| T::try_from(value).ok())
                .ok_or_else(|| format!("query value {value} is not a valid {element_type} value"))
        })
        .collect()
}

/// Build the query array for a column of `element_type`. The scanner converts `Float32`
/// queries to other float types itself.
fn query_values(
    values: Vec<f32>,
    element_type: &DataType,
) -> std::result::Result<ArrayRef, String> {
    let array: ArrayRef = match element_type {
        DataType::UInt8 => Arc::new(UInt8Array::from(integer_query_values::<u8>(
            &values,
            element_type,
        )?)),
        DataType::Int8 => Arc::new(Int8Array::from(integer_query_values::<i8>(
            &values,
            element_type,
        )?)),
        _ => Arc::new(Float32Array::from(values)),
    };
    Ok(array)
}

impl DirectoryNamespace {
    /// Convert a request's query vector(s) into the array passed to `Scanner::nearest`.
    ///
    /// Values take `element_type`, the element type of the searched column, when it is an
    /// integer type, and stay `Float32` otherwise.
    ///
    /// `single_vector` becomes a flat array. `multi_vector` becomes a
    /// `FixedSizeListArray` with one row per vector, which the scanner runs as a
    /// batch search against a fixed-size-list column. For a multivector column,
    /// the rows form one multivector query while retaining the same encoding.
    /// Positive offsets are rejected because the scanner applies an offset to the
    /// combined batch result rather than once per query.
    fn query_vector_array(
        vector: &QueryTableRequestVector,
        offset: Option<i32>,
        element_type: &DataType,
    ) -> std::result::Result<Option<ArrayRef>, String> {
        let single = vector.single_vector.as_ref().filter(|v| !v.is_empty());
        let multi = vector.multi_vector.as_ref().filter(|mv| !mv.is_empty());
        let rows = match (single, multi) {
            (Some(_), Some(_)) => {
                return Err("provide either single_vector or multi_vector, not both".to_string());
            }
            (Some(single), None) => return query_values(single.clone(), element_type).map(Some),
            (None, Some(rows)) => rows,
            (None, None) => return Ok(None),
        };
        if let Some(offset) = offset.filter(|&offset| offset > 0) {
            return Err(format!(
                "multi_vector batch search does not support offset > 0: offset={offset}; \
                 offset is applied to the combined result instead of once per query"
            ));
        }
        if let Some(i) = rows.iter().position(|r| r.is_empty()) {
            return Err(format!("multi_vector row {} is empty", i));
        }
        let dim = rows[0].len();
        if let Some((i, row)) = rows.iter().enumerate().find(|(_, r)| r.len() != dim) {
            return Err(format!(
                "all multi_vector rows must have the same dimension: row 0 has {} values but row {} has {}",
                dim,
                i,
                row.len()
            ));
        }
        let dim_i32 = i32::try_from(dim)
            .map_err(|_| format!("multi_vector dimension {} is too large", dim))?;
        let total_values = rows.len().checked_mul(dim).ok_or_else(|| {
            format!(
                "multi_vector has too many values: {} rows of dimension {}",
                rows.len(),
                dim
            )
        })?;
        let mut flat = Vec::with_capacity(total_values);
        rows.iter().for_each(|row| flat.extend_from_slice(row));
        let values = query_values(flat, element_type)?;
        let list = FixedSizeListArray::try_new(
            Arc::new(ArrowField::new("item", values.data_type().clone(), true)),
            dim_i32,
            values,
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(Some(Arc::new(list)))
    }

    /// Configure the scanner used to execute, explain, or analyze a namespace query.
    pub(super) fn apply_query_params_to_scanner(
        scanner: &mut Scanner,
        schema: &Schema,
        request: &QueryTableRequest,
    ) -> Result<()> {
        let vector_column = request.vector_column.as_deref().unwrap_or("vector");
        // `nearest` below reports a missing or unsuitable column.
        let element_type = get_vector_type(schema, vector_column)
            .map_or(DataType::Float32, |(_, element_type)| element_type);
        let query_array = Self::query_vector_array(&request.vector, request.offset, &element_type)
            .map_err(|e| NamespaceError::InvalidInput {
                message: format!("Invalid vector search: {}", e),
            })?;
        let has_vector_query = query_array.is_some();

        // Set prefilter before initializing the vector query.
        if let Some(prefilter) = request.prefilter {
            scanner.prefilter(prefilter);
        }

        if let Some(query_array) = query_array {
            let k = if request.k > 0 {
                request.k as usize
            } else {
                10
            };
            // The scanner takes the offset out of the neighbors it finds, so find that many
            // more to return k rows after it. A negative offset is rejected below.
            let num_skipped = request
                .offset
                .and_then(|offset| usize::try_from(offset).ok())
                .unwrap_or(0);
            let num_neighbors = k.saturating_add(num_skipped);
            scanner
                .nearest(vector_column, query_array.as_ref(), num_neighbors)
                .map_err(|e| NamespaceError::InvalidInput {
                    message: format!("Invalid vector search: {:?}", e),
                })?;

            if let Some(ref distance_type) = request.distance_type {
                let metric = if distance_type.eq_ignore_ascii_case("inner_product") {
                    MetricType::Dot
                } else {
                    MetricType::try_from(distance_type.as_str()).map_err(|_| {
                        NamespaceError::InvalidInput {
                            message: format!("Unknown distance type: {}", distance_type),
                        }
                    })?
                };
                scanner.distance_metric(metric);
            }

            apply_probe_bounds(
                scanner,
                request.nprobes,
                request.minimum_nprobes,
                request.maximum_nprobes,
            )?;

            if let Some(ef) = request.ef {
                scanner.ef(
                    usize::try_from(ef).map_err(|_| NamespaceError::InvalidInput {
                        message: format!("ef must be non-negative, got {ef}"),
                    })?,
                );
            }

            if let Some(refine_factor) = request.refine_factor {
                scanner.refine(u32::try_from(refine_factor).map_err(|_| {
                    NamespaceError::InvalidInput {
                        message: format!("refine_factor must be non-negative, got {refine_factor}"),
                    }
                })?);
            }

            if request.lower_bound.is_some() || request.upper_bound.is_some() {
                scanner.distance_range(request.lower_bound, request.upper_bound);
            }

            if let Some(bypass) = request.bypass_vector_index {
                scanner.use_index(!bypass);
            }
        }

        if request.fast_search == Some(true) {
            scanner.fast_search();
        }

        if let Some(fts_query) = request.full_text_query.as_deref() {
            let fts = if let Some(string_query) = fts_query.string_query.as_deref() {
                let mut fts = FullTextSearchQuery::new(string_query.query.clone());
                if let Some(columns) = &string_query.columns
                    && !columns.is_empty()
                {
                    fts = fts
                        .with_columns(columns)
                        .map_err(|e| NamespaceError::InvalidInput {
                            message: format!("Invalid FTS columns: {:?}", e),
                        })?;
                }
                Some(fts)
            } else {
                fts_query
                    .structured_query
                    .as_deref()
                    .map(|structured| build_engine_fts_query(&structured.query))
                    .transpose()?
                    .map(FullTextSearchQuery::new_query)
            };

            if let Some(fts) = fts {
                scanner
                    .full_text_search(fts)
                    .map_err(|e| NamespaceError::InvalidInput {
                        message: format!("Invalid full text search: {:?}", e),
                    })?;
            }
        }

        if let Some(ref columns) = request.columns {
            if let Some(ref column_names) = columns.column_names
                && !column_names.is_empty()
            {
                scanner
                    .project(column_names)
                    .map_err(|e| NamespaceError::InvalidInput {
                        message: format!("Invalid column projection: {:?}", e),
                    })?;
            } else if let Some(ref column_aliases) = columns.column_aliases
                && !column_aliases.is_empty()
            {
                let transform_pairs: Vec<_> = column_aliases
                    .iter()
                    .map(|(alias, sql)| (alias.as_str(), sql.as_str()))
                    .collect();
                scanner
                    .project_with_transform(&transform_pairs)
                    .map_err(|e| NamespaceError::InvalidInput {
                        message: format!("Invalid column alias expression: {:?}", e),
                    })?;
            }
        }

        if let Some(ref filter) = request.filter
            && !filter.is_empty()
        {
            scanner
                .filter(filter)
                .map_err(|e| NamespaceError::InvalidInput {
                    message: format!("Invalid filter expression: {:?}", e),
                })?;
        }

        if request.with_row_id == Some(true) {
            scanner.with_row_id();
        }

        // Vector search applies k in nearest(), on top of the offset. A scalar query uses
        // a scan limit only when k is positive. Both skip the offset here.
        let limit = (!has_vector_query && request.k > 0).then_some(i64::from(request.k));
        let offset = request.offset.map(i64::from);
        if limit.is_some() || offset.is_some() {
            scanner
                .limit(limit, offset)
                .map_err(|e| NamespaceError::InvalidInput {
                    message: if has_vector_query {
                        format!("Invalid offset: {:?}", e)
                    } else {
                        format!("Invalid limit/offset: {:?}", e)
                    },
                })?;
        }

        Ok(())
    }
}

/// Maps a namespace structured `FtsQuery` model into the engine `FtsQuery`. Mirrors the mapping the
/// JNI scanner performs for `fragment.newScan(fullTextQuery)`.
pub(super) fn build_engine_fts_query(
    query: &lance_namespace::models::FtsQuery,
) -> std::result::Result<FtsQuery, NamespaceError> {
    if let Some(ref m) = query.r#match {
        Ok(FtsQuery::Match(build_engine_match_query(m)?))
    } else if let Some(ref p) = query.phrase {
        let mut phrase = PhraseQuery::new(p.terms.clone());
        if let Some(ref column) = p.column {
            phrase = phrase.with_column(Some(column.clone()));
        }
        if let Some(slop) = p.slop {
            let slop = u32::try_from(slop).map_err(|_| NamespaceError::InvalidInput {
                message: format!("slop must be non-negative, got {slop}"),
            })?;
            phrase = phrase.with_slop(slop);
        }
        Ok(FtsQuery::Phrase(phrase))
    } else if let Some(ref mm) = query.multi_match {
        let match_queries = mm
            .match_queries
            .iter()
            .map(build_engine_match_query)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(FtsQuery::MultiMatch(MultiMatchQuery { match_queries }))
    } else if let Some(ref b) = query.boolean {
        let mut clauses: Vec<(Occur, FtsQuery)> = Vec::new();
        for clause in &b.must {
            clauses.push((Occur::Must, build_engine_fts_query(clause)?));
        }
        for clause in &b.should {
            clauses.push((Occur::Should, build_engine_fts_query(clause)?));
        }
        for clause in &b.must_not {
            clauses.push((Occur::MustNot, build_engine_fts_query(clause)?));
        }
        Ok(FtsQuery::Boolean(BooleanQuery::new(clauses)))
    } else if let Some(ref boost) = query.boost {
        let positive = build_engine_fts_query(&boost.positive)?;
        let negative = build_engine_fts_query(&boost.negative)?;
        Ok(FtsQuery::Boost(BoostQuery::new(
            positive,
            negative,
            boost.negative_boost,
        )))
    } else {
        Err(NamespaceError::InvalidInput {
            message: "structured_query.query must set exactly one of match, phrase, multi_match, \
                      boolean, or boost"
                .to_string(),
        })
    }
}

fn build_engine_match_query(
    m: &lance_namespace::models::MatchQuery,
) -> std::result::Result<MatchQuery, NamespaceError> {
    let mut match_query = MatchQuery::new(m.terms.clone());
    if let Some(ref column) = m.column {
        match_query = match_query.with_column(Some(column.clone()));
    }
    if let Some(boost) = m.boost {
        match_query = match_query.with_boost(boost);
    }
    if let Some(fuzziness) = m.fuzziness {
        let fuzziness = u32::try_from(fuzziness).map_err(|_| NamespaceError::InvalidInput {
            message: format!("fuzziness must be non-negative, got {fuzziness}"),
        })?;
        match_query = match_query.with_fuzziness(Some(fuzziness));
    }
    if let Some(max_expansions) = m.max_expansions {
        let max_expansions =
            usize::try_from(max_expansions).map_err(|_| NamespaceError::InvalidInput {
                message: format!("max_expansions must be non-negative, got {max_expansions}"),
            })?;
        match_query = match_query.with_max_expansions(max_expansions);
    }
    if let Some(ref operator) = m.operator {
        let op =
            Operator::try_from(operator.as_str()).map_err(|e| NamespaceError::InvalidInput {
                message: format!("Invalid FTS operator: {:?}", e),
            })?;
        match_query = match_query.with_operator(op);
    }
    if let Some(prefix_length) = m.prefix_length {
        let prefix_length =
            u32::try_from(prefix_length).map_err(|_| NamespaceError::InvalidInput {
                message: format!("prefix_length must be non-negative, got {prefix_length}"),
            })?;
        match_query = match_query.with_prefix_length(prefix_length);
    }
    Ok(match_query)
}
