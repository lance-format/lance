// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt::Write;
use std::iter::Peekable;
use std::sync::{Arc, Mutex};

use arrow::pyarrow::PyArrowType;
use arrow_array::{ArrayRef, RecordBatch, UInt64Array};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Schema};
use datafusion::common::{DFSchema, tree_node::TreeNode};
use datafusion::logical_expr::{Expr, ExprSchemable, Volatility};
use lance::Dataset;
use lance::dataset::{SnapshotIdentity, retrieval::evaluate_assigned_scalar_filter};
use lance_datafusion::planner::Planner;
use lance_select::result::IndexExprResultWireFormat;
use lance_select::{IndexExprResult, MaskDomain, RowAddrMask, RowAddrSelection};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyInt, PySequence, PyString};
use roaring::{RoaringBitmap, bitmap::IntoIter};
use uuid::Uuid;

use crate::bitmap::{PyBitmap, value_from_py};
use crate::error::PythonErrorExt;
use crate::rt;

fn sequence<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PySequence>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a finite sequence"
        )));
    }
    value.cast::<PySequence>().cloned().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a finite sequence, not an iterator"))
    })
}

fn scope_from_python(value: &Bound<'_, PyAny>) -> PyResult<Arc<RoaringBitmap>> {
    if let Ok(bitmap) = value.extract::<PyBitmap>() {
        return Ok(bitmap.0);
    }
    let values = sequence(value, "scope_fragments")?;
    let mut scope = RoaringBitmap::new();
    for position in 0..values.len()? {
        let value = values.get_item(position)?;
        if value.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "scope_fragments must not contain bools",
            ));
        }
        scope.insert(value_from_py(&value)?);
    }
    Ok(Arc::new(scope))
}

fn segments_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<Uuid>> {
    let values = sequence(value, "assigned_segments")?;
    let uuid_type = value.py().import("uuid")?.getattr("UUID")?;
    (0..values.len()?)
        .map(|position| {
            let value = values.get_item(position)?;
            let text = if value.is_instance_of::<PyString>() {
                value.extract::<String>()?
            } else if value.is_instance(&uuid_type)? {
                value.str()?.to_str()?.to_owned()
            } else {
                return Err(PyTypeError::new_err(format!(
                    "assigned_segments[{position}] must be a UUID string or uuid.UUID"
                )));
            };
            Uuid::parse_str(&text).map_err(|error| {
                PyValueError::new_err(format!(
                    "invalid segment UUID at position {position}: {error}"
                ))
            })
        })
        .collect()
}

// Inspect before optimize_expr can fold query-local values such as now().
fn validate_row_predicate(expr: &Expr) -> lance::Result<()> {
    let unsupported = expr.exists(|node| {
        Ok(match node {
            Expr::ScalarFunction(function) => {
                function.func.signature().volatility != Volatility::Immutable
                    || !lance_datafusion::udf::is_builtin_scalar_udf(function.func.as_ref())
            }
            Expr::HigherOrderFunction(function) => {
                function.func.signature().volatility != Volatility::Immutable
                    || !lance_datafusion::udf::is_builtin_higher_order_udf(function.func.as_ref())
            }
            Expr::ScalarVariable(..)
            | Expr::Exists(_)
            | Expr::ScalarSubquery(_)
            | Expr::InSubquery(_)
            | Expr::SetComparison(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::AggregateFunction(_)
            | Expr::WindowFunction(_)
            | Expr::GroupingSet(_)
            | Expr::Unnest(_)
            | Expr::Placeholder(_) => true,
            _ => false,
        })
    })?;
    if unsupported {
        return Err(lance::Error::not_supported(
            "assigned scalar evaluation requires a deterministic row-level predicate using built-in immutable functions, without query-local values, variables or subqueries",
        ));
    }
    Ok(())
}

/// A checked scalar index interval over one immutable snapshot and explicit scope.
///
/// Coverage is index evaluation coverage, not a distributed task completion ledger.
/// Exact addresses can be passed to Dataset.take_row_addrs on the same snapshot.
#[pyclass(name = "ScalarIndexEvaluation", frozen, module = "lance.indices")]
pub(crate) struct PyScalarIndexEvaluation {
    dataset: Arc<Dataset>,
    bounds: Arc<IndexExprResult>,
    scope: Arc<RoaringBitmap>,
    evaluated: Arc<RoaringBitmap>,
    identity: String,
    metadata: HashMap<String, String>,
}

impl PyScalarIndexEvaluation {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate(
        py: Python<'_>,
        dataset: Arc<Dataset>,
        filter: String,
        index_name: String,
        expected_snapshot_identity: &str,
        scope_fragments: &Bound<'_, PyAny>,
        assigned_segments: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let scope = scope_from_python(scope_fragments)?;
        let assigned = segments_from_python(assigned_segments)?;
        let expected = SnapshotIdentity::parse(expected_snapshot_identity)
            .ok_or_else(|| PyValueError::new_err("invalid expected_snapshot_identity"))?;
        let identity = dataset.snapshot_identity().ok_or_else(|| {
            PyValueError::new_err("pinned snapshot has no immutable snapshot identity")
        })?;
        if identity != expected {
            return Err(PyValueError::new_err("expected_snapshot_identity mismatch"));
        }
        rt().block_on(Some(py), async move {
            let schema = Arc::new(Schema::from(dataset.schema()));
            let planner = Planner::new(schema.clone());
            let expr = planner.parse_filter_with_schema(&filter, dataset.schema())?;
            validate_row_predicate(&expr)?;
            if expr.get_type(&DFSchema::try_from(schema.as_ref().clone())?)? != DataType::Boolean {
                return Err(lance::Error::invalid_input("filter must return a Boolean"));
            }
            let expr = planner.optimize_expr(expr)?;
            let (bounds, evaluated) = evaluate_assigned_scalar_filter(
                &dataset,
                &index_name,
                &expr,
                &scope,
                &assigned,
                &[],
            )
            .await?;
            let mut scope_bytes = Vec::new();
            scope.serialize_into(&mut scope_bytes)?;
            // Arrow's Rust schema metadata requires UTF8. Keep the existing
            // Roaring payload, with an explicit text envelope rather than a new codec.
            let mut scope_text = String::from("roaring-hex:");
            for byte in scope_bytes {
                write!(scope_text, "{byte:02x}").expect("writing to String cannot fail");
            }
            let assigned = assigned.iter().map(Uuid::to_string).collect::<Vec<_>>();
            let metadata = [
                ("contract", "assigned-scalar-bounds-v1".to_owned()),
                ("snapshot_identity", identity.to_string()),
                ("dataset_version", dataset.version().version.to_string()),
                ("index_name", index_name),
                ("filter", filter),
                ("assigned_segments", serde_json::to_string(&assigned)?),
                ("scope_fragments", scope_text),
            ]
            .into_iter()
            .map(|(key, value)| (format!("lance.scalar.{key}"), value))
            .collect();
            Ok(Self {
                dataset,
                bounds: Arc::new(bounds),
                scope,
                evaluated: Arc::new(evaluated),
                identity: identity.to_string(),
                metadata,
            })
        })?
        .infer_error()
    }
}

fn check_binary_size(size: usize) -> lance::Result<()> {
    if size > i32::MAX as usize {
        return Err(lance::Error::invalid_input(
            "scalar mask exceeds Arrow Binary's i32 offset limit",
        ));
    }
    Ok(())
}

fn check_mask_size(mask: &RowAddrMask) -> lance::Result<()> {
    // Each native mask is one Binary array with two polarity slots.
    let allow = mask.allow_list().map_or(0, |set| set.serialized_size());
    let block = mask.block_list().map_or(0, |set| set.serialized_size());
    let size = allow.checked_add(block).ok_or_else(|| {
        lance::Error::invalid_input("scalar mask serialized size overflows usize")
    })?;
    check_binary_size(size)
}

#[derive(Clone, Copy)]
struct BatchSize(usize);

impl FromPyObject<'_, '_> for BatchSize {
    type Error = PyErr;
    fn extract(value: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
            return Err(PyTypeError::new_err("batch_size must be an integer"));
        }
        let size = value.extract::<usize>()?;
        if size == 0 {
            return Err(PyValueError::new_err("batch_size must be positive"));
        }
        Ok(Self(size))
    }
}

#[pymethods]
impl PyScalarIndexEvaluation {
    #[getter]
    fn snapshot_identity(&self) -> &str {
        &self.identity
    }
    #[getter]
    fn scope_fragments(&self) -> PyBitmap {
        PyBitmap(self.scope.clone())
    }
    #[getter]
    fn evaluated_fragments(&self) -> PyBitmap {
        PyBitmap(self.evaluated.clone())
    }
    #[getter]
    fn bounds_are_exact(&self) -> bool {
        self.bounds.is_exact()
    }
    #[getter]
    fn requires_residual(&self) -> bool {
        !self.bounds.is_exact() || self.evaluated != self.scope
    }
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "scalar evaluation results are process-local; use Arrow IPC",
        ))
    }

    /// Return the native two-row TwoMask batch; rows are control records, not matches.
    fn to_arrow(&self, py: Python<'_>) -> PyResult<PyArrowType<RecordBatch>> {
        let batch = py
            .detach(|| {
                check_mask_size(&self.bounds.lower)?;
                if !self.bounds.is_exact() {
                    check_mask_size(&self.bounds.upper)?;
                }
                check_binary_size(self.evaluated.serialized_size())?;
                let batch = self
                    .bounds
                    .serialize(&self.evaluated, IndexExprResultWireFormat::TwoMask)?;
                let schema = Arc::new(
                    batch
                        .schema()
                        .as_ref()
                        .clone()
                        .with_metadata(self.metadata.clone()),
                );
                RecordBatch::try_new(schema, batch.columns().to_vec()).map_err(lance::Error::from)
            })
            .infer_error()?;
        Ok(PyArrowType(batch))
    }

    /// Yield owning, non-null uint64 physical-address arrays in ascending order.
    ///
    /// Requires exact bounds and complete evaluation coverage. Materialize with
    /// take_row_addrs, never take_row_ids, on the same pinned snapshot.
    #[pyo3(signature = (*, batch_size = BatchSize(65536)), text_signature = "($self, *, batch_size=65536)")]
    fn iter_row_addresses(
        &self,
        py: Python<'_>,
        batch_size: BatchSize,
    ) -> PyResult<PyScalarAddressIterator> {
        if self.requires_residual() || self.bounds.domain != MaskDomain::RowAddress {
            return Err(PyValueError::new_err(
                "row addresses require exact physical bounds and complete evaluation coverage",
            ));
        }
        let fragments = py
            .detach(|| {
                // Public metadata lookup only for mask-relevant fragments; no
                // data/index reads and no traversal of unrelated physical rows.
                let ids: Box<dyn Iterator<Item = u32> + '_> = match self.bounds.lower.allow_list() {
                    Some(allow) => Box::new(
                        allow
                            .iter()
                            .map(|(id, _)| *id)
                            .filter(|id| self.scope.contains(*id)),
                    ),
                    None => Box::new(self.scope.iter()),
                };
                ids.map(|id| {
                    let fragment = self.dataset.get_fragment(id as usize).ok_or_else(|| {
                        lance::Error::invalid_input(format!(
                            "fragment {id} is not in the pinned snapshot"
                        ))
                    })?;
                    let rows = fragment
                        .metadata()
                        .physical_rows
                        .map(|n| n as u64)
                        .ok_or_else(|| {
                            lance::Error::invalid_input(format!(
                                "fragment {id} has no physical row bound"
                            ))
                        })?;
                    if rows > 1u64 << 32 {
                        return Err(lance::Error::invalid_input(format!(
                            "fragment {id} exceeds the row-address offset domain"
                        )));
                    }
                    Ok((id, rows))
                })
                .collect::<lance::Result<Vec<_>>>()
            })
            .infer_error()?;
        Ok(PyScalarAddressIterator {
            _dataset: self.dataset.clone(),
            cursor: Mutex::new(AddressCursor::new(
                self.bounds.clone(),
                fragments,
                batch_size.0,
            )),
        })
    }
}

enum Offsets {
    Sparse(IntoIter),
    Range {
        next: u64,
        end: u64,
        excluded: Peekable<IntoIter>,
    },
}

impl Iterator for Offsets {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        match self {
            Self::Sparse(values) => values.next().map(u64::from),
            Self::Range {
                next,
                end,
                excluded,
            } => {
                while *next < *end {
                    let value = *next;
                    *next += 1;
                    while excluded
                        .peek()
                        .is_some_and(|blocked| u64::from(*blocked) < value)
                    {
                        excluded.next();
                    }
                    if excluded
                        .peek()
                        .is_some_and(|blocked| u64::from(*blocked) == value)
                    {
                        excluded.next();
                    } else {
                        return Some(value);
                    }
                }
                None
            }
        }
    }
}

struct AddressCursor {
    bounds: Arc<IndexExprResult>,
    fragments: std::vec::IntoIter<(u32, u64)>,
    current: Option<(u32, u64, Offsets)>,
    batch_size: usize,
}

impl AddressCursor {
    fn new(bounds: Arc<IndexExprResult>, fragments: Vec<(u32, u64)>, batch_size: usize) -> Self {
        Self {
            bounds,
            fragments: fragments.into_iter(),
            current: None,
            batch_size,
        }
    }

    fn next_batch(&mut self) -> Option<ArrayRef> {
        let mut values = Vec::new();
        while values.len() < self.batch_size {
            if let Some((id, rows, offsets)) = &mut self.current {
                if let Some(offset) = offsets.next()
                    && offset < *rows
                {
                    values.push((u64::from(*id) << 32) | offset);
                    continue;
                }
                // Offsets are ascending. Do not drain a dense Partial map
                // through the unallocated remainder of the u32 namespace.
                self.current = None;
            }
            let Some((id, rows)) = self.fragments.next() else {
                break;
            };
            let offsets = match &self.bounds.lower {
                RowAddrMask::AllowList(allow) => match allow.get(&id) {
                    Some(RowAddrSelection::Partial(bitmap)) => {
                        Offsets::Sparse(bitmap.clone().into_iter())
                    }
                    Some(RowAddrSelection::Full) => Offsets::Range {
                        next: 0,
                        end: rows,
                        excluded: RoaringBitmap::new().into_iter().peekable(),
                    },
                    None => continue,
                },
                RowAddrMask::BlockList(block) => match block.get(&id) {
                    Some(RowAddrSelection::Full) => continue,
                    selection => Offsets::Range {
                        next: 0,
                        end: rows,
                        excluded: match selection {
                            Some(RowAddrSelection::Partial(bitmap)) => bitmap.clone(),
                            _ => RoaringBitmap::new(),
                        }
                        .into_iter()
                        .peekable(),
                    },
                },
            };
            self.current = Some((id, rows, offsets));
        }
        (!values.is_empty()).then(|| Arc::new(UInt64Array::from(values)) as ArrayRef)
    }
}

#[pyclass(frozen, module = "lance.indices")]
pub(crate) struct PyScalarAddressIterator {
    _dataset: Arc<Dataset>,
    cursor: Mutex<AddressCursor>,
}

#[pymethods]
impl PyScalarAddressIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyArrowType<ArrayData>>> {
        py.detach(|| {
            let mut cursor = self.cursor.try_lock().map_err(|_| {
                PyRuntimeError::new_err("scalar address iterator is already in use or poisoned")
            })?;
            Ok(cursor
                .next_batch()
                .map(|array| PyArrowType(array.to_data())))
        })
    }
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "scalar address iterators are process-local",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt64Type;
    use arrow_schema::Field;
    use datafusion::logical_expr::expr::Lambda;
    use lance_select::RowAddrTreeMap;

    fn mask(kind: &str) -> RowAddrMask {
        let mut rows = RowAddrTreeMap::new();
        match kind {
            "sparse" => rows.extend([1, 3, (2u64 << 32) + 1]),
            "full" => rows.insert_fragment(0),
            "mixed" => {
                rows.insert_fragment(0);
                rows.extend([(2u64 << 32) + 1]);
            }
            "block" => {
                rows.extend([1]);
                return RowAddrMask::from_block(rows);
            }
            "block_full" => {
                rows.insert_fragment(0);
                return RowAddrMask::from_block(rows);
            }
            "empty" => {}
            _ => unreachable!(),
        }
        RowAddrMask::from_allowed(rows)
    }

    #[test]
    fn exact_mask_cursor_cases() {
        // The standalone binding crate has no rstest dependency. Keep the
        // parameter matrix local rather than adding an external test dependency.
        for (kind, expected) in [
            ("sparse", vec![1, 3, (2u64 << 32) + 1]),
            ("full", vec![0, 1, 2, 3]),
            ("mixed", vec![0, 1, 2, 3, (2u64 << 32) + 1]),
            ("block", vec![0, 2, 3, 2u64 << 32, (2u64 << 32) + 1]),
            ("block_full", vec![2u64 << 32, (2u64 << 32) + 1]),
            ("empty", vec![]),
        ] {
            for size in [1, 3, 65536] {
                check_exact_cursor(kind, &expected, size);
            }
        }
    }

    fn check_exact_cursor(kind: &str, expected: &[u64], size: usize) {
        let mask = mask(kind);
        // Establish the actual conversion branch, not merely equal membership.
        match kind {
            "full" | "mixed" => assert!(matches!(
                mask.allow_list().unwrap().get(&0),
                Some(RowAddrSelection::Full)
            )),
            "block_full" => assert!(matches!(
                mask.block_list().unwrap().get(&0),
                Some(RowAddrSelection::Full)
            )),
            "block" => assert!(matches!(
                mask.block_list().unwrap().get(&0),
                Some(RowAddrSelection::Partial(_))
            )),
            "sparse" => assert!(matches!(
                mask.allow_list().unwrap().get(&0),
                Some(RowAddrSelection::Partial(_))
            )),
            _ => assert!(mask.allow_list().is_some()),
        }
        let bounds = Arc::new(IndexExprResult::exact(mask));
        let fragments = vec![(0, 4), (2, 2)];
        let mut first = AddressCursor::new(bounds.clone(), fragments.clone(), size);
        let mut second = AddressCursor::new(bounds, fragments, size);
        let mut actual = Vec::new();
        while let Some(array) = first.next_batch() {
            assert!(!array.is_empty() && array.len() <= size);
            assert_eq!(array.null_count(), 0);
            actual.extend_from_slice(array.as_primitive::<UInt64Type>().values());
        }
        assert_eq!(actual, expected);
        let second_values = std::iter::from_fn(|| second.next_batch())
            .flat_map(|array| array.as_primitive::<UInt64Type>().values().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(second_values, expected);
        assert!(first.next_batch().is_none());
    }

    #[test]
    fn clipped_and_maximum_offsets() {
        let rows = RowAddrTreeMap::from_iter([1, 3, u32::MAX as u64]);
        let bounds = Arc::new(IndexExprResult::exact(RowAddrMask::from_allowed(rows)));
        let mut clipped = AddressCursor::new(bounds, vec![(0, 3)], 8);
        assert_eq!(
            clipped
                .next_batch()
                .unwrap()
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[1]
        );
        assert!(clipped.next_batch().is_none());
        let mut end = Offsets::Range {
            next: u64::from(u32::MAX) - 1,
            end: 1u64 << 32,
            excluded: RoaringBitmap::new().into_iter().peekable(),
        };
        assert_eq!(end.next(), Some(u64::from(u32::MAX) - 1));
        assert_eq!(end.next(), Some(u64::from(u32::MAX)));
        assert_eq!(end.next(), None);
        let mut blocked_end = Offsets::Range {
            next: u64::from(u32::MAX) - 1,
            end: 1u64 << 32,
            excluded: RoaringBitmap::from_iter([u32::MAX]).into_iter().peekable(),
        };
        assert_eq!(blocked_end.next(), Some(u64::from(u32::MAX) - 1));
        assert_eq!(blocked_end.next(), None);
        assert_eq!(blocked_end.next(), None);

        let mut full = RowAddrTreeMap::new();
        full.insert_fragment(0);
        full.insert_fragment(2);
        let mut empty_fragment = AddressCursor::new(
            Arc::new(IndexExprResult::exact(RowAddrMask::from_allowed(full))),
            vec![(0, 0), (2, 2)],
            3,
        );
        assert_eq!(
            empty_fragment
                .next_batch()
                .unwrap()
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[2u64 << 32, (2u64 << 32) + 1]
        );
        assert!(empty_fragment.next_batch().is_none());

        let mut blocked = RowAddrTreeMap::from_iter([(2u64 << 32) + 1]);
        blocked.insert_fragment(0);
        assert!(matches!(blocked.get(&0), Some(RowAddrSelection::Full)));
        assert!(matches!(
            blocked.get(&2),
            Some(RowAddrSelection::Partial(_))
        ));
        let mut mixed = AddressCursor::new(
            Arc::new(IndexExprResult::exact(RowAddrMask::from_block(blocked))),
            vec![(0, 2), (2, 3)],
            1,
        );
        for expected in [2u64 << 32, (2u64 << 32) + 2] {
            assert_eq!(
                mixed
                    .next_batch()
                    .unwrap()
                    .as_primitive::<UInt64Type>()
                    .values()
                    .as_ref(),
                &[expected]
            );
        }
        assert!(mixed.next_batch().is_none());
        assert!(mixed.next_batch().is_none());

        let expected = (u64::from(u32::MAX - 1) << 32) | u64::from(u32::MAX);
        let mut high = AddressCursor::new(
            Arc::new(IndexExprResult::exact(RowAddrMask::from_allowed(
                RowAddrTreeMap::from_iter([expected]),
            ))),
            vec![(u32::MAX - 1, 1u64 << 32)],
            3,
        );
        assert_eq!(
            high.next_batch()
                .unwrap()
                .as_primitive::<UInt64Type>()
                .values()
                .as_ref(),
            &[expected]
        );
        assert!(high.next_batch().is_none());
    }

    #[test]
    fn arrow_binary_boundaries() {
        assert!(check_binary_size(i32::MAX as usize).is_ok());
        assert!(check_binary_size(i32::MAX as usize + 1).is_err());
    }

    #[test]
    fn two_mask_preserves_refined_bounds_and_coverage() {
        let bounds = IndexExprResult::new(
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1])),
            RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1, 2])),
        );
        let coverage = RoaringBitmap::from_iter([0, 2]);
        let batch = bounds
            .serialize(&coverage, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let (decoded, evaluated) = IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(decoded.domain, MaskDomain::RowAddress);
        assert!(!decoded.is_exact());
        assert_eq!(evaluated, coverage);
    }

    #[test]
    fn determinism_before_folding() {
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            true,
        )])));
        for sql in [
            "FALSE AND random() > 0",
            "TRUE OR now() > TIMESTAMP '2000-01-01'",
            "CASE WHEN TRUE THEN value > 0 ELSE random() > 0 END",
            "value = CAST(random() AS BIGINT)",
            "coalesce(CASE WHEN TRUE THEN value > 0 ELSE random() > 0 END, FALSE)",
        ] {
            let expr = planner.parse_filter(sql).unwrap_or_else(|error| {
                panic!("parser/resolution failed before visitor for {sql}: {error}")
            });
            let error = validate_row_predicate(&expr).unwrap_err();
            assert!(
                matches!(error, lance::Error::NotSupported { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("deterministic"));
        }
        let body = planner.parse_filter("random() > 0").unwrap();
        let lambda = Expr::Lambda(Lambda::new(vec!["x".to_owned()], body));
        assert!(matches!(
            validate_row_predicate(&lambda),
            Err(lance::Error::NotSupported { .. })
        ));
        let literal = planner
            .parse_filter("value > 1 AND TIMESTAMP '2020-01-01' > TIMESTAMP '2000-01-01'")
            .unwrap();
        validate_row_predicate(&literal).unwrap();
        planner.optimize_expr(literal).unwrap();
    }
}
