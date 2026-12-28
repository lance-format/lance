// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow::pyarrow::PyArrowType;
use arrow_array::builder::StringBuilder;
use arrow_array::{Float32Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance::dataset::SnapshotIdentity;
use lance::dataset::retrieval::{CheckedIndexedBm25, MaskDomain};
use lance::index::DatasetIndexExt;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::FullTextSearchQuery;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyInt};
use uuid::Uuid;

use crate::error::PythonErrorExt;
use crate::rt;
use crate::scanner::PyFullTextQuery;

/// Enforce Python integer semantics before usize extraction (bool is an int).
fn size_argument(value: &Bound<'_, PyAny>, name: &str, positive: bool) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!("{name} must be an integer")));
    }
    let size = value.extract::<usize>()?;
    if positive && size == 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be positive, got {size}"
        )));
    }
    Ok(size)
}

/// Owns the pinned native request; no borrowed Python state survives import.
#[pyclass(name = "_CheckedIndexedBm25", frozen, module = "lance.lance")]
pub(crate) struct PyCheckedIndexedBm25 {
    checked: Arc<CheckedIndexedBm25>,
    identity: String,
    order: Vec<Uuid>,
    ordinals: HashMap<Uuid, usize>,
    metadata: HashMap<String, String>,
}

impl PyCheckedIndexedBm25 {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn import(
        py: Python<'_>,
        dataset: Arc<Dataset>,
        query: PyFullTextQuery,
        index_name: String,
        statistics: &Bound<'_, PyBytes>,
        expected_snapshot_identity: &str,
        max_import_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let budget = size_argument(max_import_bytes, "max_import_bytes", true)?;
        if index_name.is_empty() {
            return Err(PyValueError::new_err("index_name must not be empty"));
        }
        if statistics.as_bytes().len() > budget {
            return Err(PyValueError::new_err(format!(
                "statistics has {} bytes, exceeding max_import_bytes {budget}",
                statistics.as_bytes().len()
            )));
        }
        let expected = SnapshotIdentity::parse(expected_snapshot_identity)
            .ok_or_else(|| PyValueError::new_err("invalid expected_snapshot_identity"))?;
        let identity = dataset.snapshot_identity().ok_or_else(|| {
            PyValueError::new_err("pinned snapshot has no immutable snapshot identity")
        })?;
        if identity != expected {
            return Err(PyValueError::new_err("expected_snapshot_identity mismatch"));
        }
        // Bound the copy while attached. Neither bytes nor query borrows Python
        // memory while the runtime releases the GIL.
        let payload = statistics.as_bytes().to_vec();
        let query = FullTextSearchQuery::new_query(query.inner);
        rt().block_on(Some(py), async move {
            let checked =
                CheckedIndexedBm25::try_from_bytes(dataset, &index_name, &query, &payload, budget)
                    .await?;
            let segments = checked
                .dataset()
                .load_indices_by_name(checked.index_name())
                .await?;
            let order: Vec<_> = segments.iter().map(|segment| segment.uuid).collect();
            let mut sorted = order.clone();
            sorted.sort_unstable();
            if sorted != checked.corpus_segment_uuids() {
                return Err(lance::Error::invalid_input(
                    "native ordered FTS corpus differs from checked corpus",
                ));
            }
            let ordinals = order.iter().enumerate().map(|(i, id)| (*id, i)).collect();
            let stable = checked.dataset().manifest().uses_stable_row_ids();
            let metadata = [
                ("contract", "checked-indexed-match-v1".to_owned()),
                ("snapshot_identity", identity.to_string()),
                (
                    "dataset_version",
                    checked.dataset().version().version.to_string(),
                ),
                ("index_name", checked.index_name().to_owned()),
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
            Ok(Self {
                checked: Arc::new(checked),
                identity: identity.to_string(),
                order,
                ordinals,
                metadata,
            })
        })?
        .infer_error()
    }
}

#[pymethods]
impl PyCheckedIndexedBm25 {
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "checked BM25 state is process-local and cannot be pickled",
        ))
    }

    #[getter]
    fn snapshot_identity(&self) -> &str {
        &self.identity
    }

    #[getter]
    fn segment_order(&self) -> Vec<String> {
        self.order.iter().map(Uuid::to_string).collect()
    }

    #[pyo3(signature = (segment_uuids, *, segment_limit = None))]
    fn search_indexed_segments(
        &self,
        py: Python<'_>,
        segment_uuids: Vec<String>,
        segment_limit: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyArrowType<RecordBatch>> {
        let limit = segment_limit
            .map(|value| size_argument(value, "segment_limit", false))
            .transpose()?;
        let ids = segment_uuids
            .iter()
            .enumerate()
            .map(|(i, value)| {
                Uuid::parse_str(value).map_err(|error| {
                    PyValueError::new_err(format!("invalid segment UUID at position {i}: {error}"))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let checked = self.checked.clone();
        let ordinals = &self.ordinals;
        let mut metadata = self.metadata.clone();
        metadata.insert(
            "lance.fts.segment_limit".to_owned(),
            limit.map_or_else(|| "null".to_owned(), |value| value.to_string()),
        );
        let batch = rt()
            .block_on(Some(py), async move {
                // Admit the complete original list before the zero-limit shortcut
                // or any posting search; do not silently deduplicate assignments.
                checked
                    .search_indexed_segments(
                        &ids,
                        Some(0),
                        None,
                        MaskDomain::RowId,
                        Arc::new(NoOpMetricsCollector),
                    )
                    .await?;
                let mut assigned = ids
                    .into_iter()
                    .map(|id| {
                        ordinals
                            .get(&id)
                            .copied()
                            .map(|ordinal| (ordinal, id))
                            .ok_or_else(|| {
                                lance::Error::invalid_input(
                                    "checked segment missing native ordinal",
                                )
                            })
                    })
                    .collect::<lance::Result<Vec<_>>>()?;
                assigned.sort_unstable_by_key(|(ordinal, _)| *ordinal);
                let mut row_ids = Vec::new();
                let mut scores = Vec::new();
                let mut uuids = StringBuilder::new();
                let mut segment_ordinals = Vec::new();
                let mut ranks = Vec::new();
                if limit != Some(0) {
                    for (ordinal, id) in assigned {
                        let hits = checked
                            .search_indexed_segments(
                                &[id],
                                limit,
                                None,
                                MaskDomain::RowId,
                                Arc::new(NoOpMetricsCollector),
                            )
                            .await?;
                        let count = hits.row_ids.len();
                        let uuid = id.to_string();
                        count
                            .checked_mul(uuid.len())
                            .and_then(|bytes| uuids.values_slice().len().checked_add(bytes))
                            .filter(|bytes| *bytes <= i32::MAX as usize)
                            .ok_or_else(|| {
                                lance::Error::invalid_input(
                                    "segment UUID values exceed Arrow UTF8 offset capacity",
                                )
                            })?;
                        // Validate the final offset before append_value can panic;
                        // no per-candidate owned UUID strings are needed.
                        row_ids.extend(hits.row_ids);
                        scores.extend(hits.scores);
                        for _ in 0..count {
                            uuids.append_value(&uuid);
                        }
                        segment_ordinals.extend(std::iter::repeat_n(ordinal as u64, count));
                        ranks.extend(0..count as u64);
                    }
                }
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
                Ok(RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(UInt64Array::from(row_ids)),
                        Arc::new(Float32Array::from(scores)),
                        Arc::new(uuids.finish()),
                        Arc::new(UInt64Array::from(segment_ordinals)),
                        Arc::new(UInt64Array::from(ranks)),
                    ],
                )?)
            })?
            .infer_error()?;
        Ok(PyArrowType(batch))
    }
}
