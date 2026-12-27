// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::bitmap::{PyBitmap, bitmap_from_iterable, is_int, value_from_py};
use crate::dataset::base_path::DatasetBasePath;
use crate::error::PythonErrorExt;
use crate::schema::LanceSchema;
use crate::utils::{PyLance, class_name, export_vec, extract_vec};
use arrow::pyarrow::{FromPyArrow, PyArrowType};
use arrow_array::{ArrayRef, make_array};
use arrow_data::ArrayData;
use arrow_schema::Schema as ArrowSchema;
use lance::dataset::transaction::{
    DataOverlayGroup, DataReplacementGroup, Operation, RewriteGroup, RewrittenIndex, Transaction,
    UpdateMap, UpdateMapEntry, UpdateMode, UpdatedFragmentOffsets,
};
use lance::datatypes::{Field, Schema};
use lance_table::format::key_existence::{
    BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS, BLOOM_FILTER_DEFAULT_PROBABILITY, FilterType,
    KeyExistenceFilter,
};
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{BasePath, DataFile, Fragment, IndexFile, IndexMetadata};
use lance_table::system_index::mem_wal::CompactedSsTable;
use pyo3::exceptions::PyValueError;
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3::{Bound, FromPyObject, PyAny, PyResult, Python};
use pyo3::{intern, prelude::*};
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

// IndexFile bindings
impl FromPyObject<'_, '_> for PyLance<IndexFile> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let path = ob.getattr("path")?.extract()?;
        let size_bytes = ob.getattr("size_bytes")?.extract()?;
        let file_metadata_size_bytes = match ob.getattr("file_metadata_size_bytes") {
            Ok(val) => match val.extract::<Option<u64>>()? {
                Some(0) => {
                    return Err(PyValueError::new_err(
                        "file_metadata_size_bytes must be positive",
                    ));
                }
                Some(v) => std::num::NonZeroU64::new(v),
                None => None,
            },
            Err(_) => None,
        };
        // Tolerate objects predating the content digest: absent means the file
        // carries no digest (legacy or imported content).
        let digest: Option<Vec<u8>> = match ob.getattr("digest") {
            Ok(value) => value.extract::<Option<Vec<u8>>>()?,
            Err(_) => None,
        };
        Ok(Self(IndexFile {
            path,
            size_bytes,
            file_metadata_size_bytes,
            digest,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&IndexFile> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .expect("Failed to import lance module");

        let cls = namespace
            .getattr("IndexFile")
            .expect("Failed to get IndexFile class");
        let file_metadata_size_bytes = self
            .0
            .file_metadata_size_bytes
            .map(std::num::NonZeroU64::get);
        cls.call1((
            self.0.path.clone(),
            self.0.size_bytes,
            file_metadata_size_bytes,
            self.0.digest.clone(),
        ))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<IndexFile> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyLance(&self.0).into_pyobject(py)
    }
}

// IndexMetadata bindings
impl FromPyObject<'_, '_> for PyLance<IndexMetadata> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let uuid = ob.getattr("uuid")?.to_string();
        let name = ob.getattr("name")?.extract()?;
        let fields = ob.getattr("fields")?.extract()?;
        let dataset_version = ob.getattr("dataset_version")?.extract()?;
        let index_version = ob.getattr("index_version")?.extract()?;
        let fragment_ids = ob.getattr("fragment_ids")?;
        let created_at = ob.getattr("created_at")?.extract()?;

        let fragment_bitmap = Some(extract_fragment_bitmap(&fragment_ids)?);
        let base_id: Option<u32> = ob
            .getattr("base_id")?
            .extract::<Option<i64>>()?
            .map(|id| id as u32);

        let files: Option<Vec<IndexFile>> = ob
            .getattr("files")?
            .extract::<Option<Vec<PyLance<IndexFile>>>>()?
            .map(|v| v.into_iter().map(|f| f.0).collect());
        let index_details = match ob.getattr("index_details") {
            Ok(details) => details
                .extract::<Option<(String, Vec<u8>)>>()?
                .map(|(type_url, value)| Arc::new(prost_types::Any { type_url, value })),
            Err(_) => None,
        };
        // Tolerate an object predating this attribute, as with `index_details`
        // above: absent means the index carries no covered columns.
        let covering_fields: Vec<i32> = match ob.getattr("covering_fields") {
            Ok(value) => value.extract()?,
            Err(_) => Vec::new(),
        };

        // Tolerate objects predating these attributes; absent means no
        // clustering reference and no generic metadata.
        let clustering_id: Option<u32> = match ob.getattr("clustering_id") {
            Ok(value) => value.extract::<Option<u32>>()?,
            Err(_) => None,
        };
        let metadata: HashMap<String, String> = match ob.getattr("metadata") {
            Ok(value) => value.extract()?,
            Err(_) => HashMap::new(),
        };
        let local_fragment_aliases: BTreeMap<u32, u32> =
            match ob.getattr(intern!(ob.py(), "local_fragment_aliases")) {
                Ok(value) => value.extract()?,
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(ob.py()) => {
                    BTreeMap::new()
                }
                Err(err) => return Err(err),
            };
        let minor_version: u32 = match ob.getattr("minor_version") {
            Ok(value) => value.extract()?,
            Err(_) => 0,
        };
        // Tolerate objects predating explicit ownership and content digests.
        let column_group_id: Option<u32> = match ob.getattr("column_group_id") {
            Ok(value) => value.extract::<Option<u32>>()?,
            Err(_) => None,
        };
        let content_digest: Option<Vec<u8>> = match ob.getattr("content_digest") {
            Ok(value) => value.extract::<Option<Vec<u8>>>()?,
            Err(_) => None,
        };

        Ok(Self(IndexMetadata {
            uuid: Uuid::parse_str(&uuid).map_err(|e| PyValueError::new_err(e.to_string()))?,
            name,
            fields,
            covering_fields,
            dataset_version,
            fragment_bitmap,
            index_details,
            index_version,
            created_at,
            base_id,
            files,
            column_group_id,
            content_digest,
            clustering_id,
            metadata,
            local_fragment_aliases,
            minor_version,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&IndexMetadata> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .expect("Failed to import lance module");

        let uuid = self.0.uuid.to_string();
        let name = &self.0.name;
        let fields = &self.0.fields;
        let covering_fields = &self.0.covering_fields;
        let dataset_version = self.0.dataset_version;
        let index_version = self.0.index_version;
        let fragment_ids = PyBitmap::new(self.0.fragment_bitmap.clone().unwrap_or_default());
        let created_at = self.0.created_at;
        let base_id = self.0.base_id.map(|id| id as i64);
        let files = self
            .0
            .files
            .as_ref()
            .map(|f| export_vec(py, f.as_slice()))
            .transpose()?;
        let index_details = self
            .0
            .index_details
            .as_ref()
            .map(|details| (details.type_url.clone(), details.value.clone()));

        let cls = namespace
            .getattr("Index")
            .expect("Failed to get Index class");
        // PyO3 accepts at most twelve positional arguments in one tuple; the
        // trailing dataclass fields go by keyword.
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "clustering_id"), self.0.clustering_id)?;
        kwargs.set_item(intern!(py, "metadata"), self.0.metadata.clone())?;
        kwargs.set_item(
            intern!(py, "local_fragment_aliases"),
            self.0.local_fragment_aliases.clone(),
        )?;
        kwargs.set_item(intern!(py, "minor_version"), self.0.minor_version)?;
        kwargs.set_item(intern!(py, "column_group_id"), self.0.column_group_id)?;
        kwargs.set_item(intern!(py, "content_digest"), self.0.content_digest.clone())?;
        cls.call(
            (
                uuid,
                name.clone(),
                fields.clone(),
                dataset_version,
                fragment_ids,
                index_version,
                created_at,
                base_id,
                files,
                index_details,
                covering_fields.clone(),
            ),
            Some(&kwargs),
        )
    }
}

impl<'py> IntoPyObject<'py> for PyLance<IndexMetadata> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyLance(&self.0).into_pyobject(py)
    }
}

impl FromPyObject<'_, '_> for PyLance<DataReplacementGroup> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let fragment_id = ob.getattr("fragment_id")?.extract::<u64>()?;
        let new_file = &ob.getattr("new_file")?.extract::<PyLance<DataFile>>()?;

        Ok(Self(DataReplacementGroup(fragment_id, new_file.0.clone())))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&DataReplacementGroup> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .expect("Failed to import LanceOperation namespace");

        let fragment_id = self.0.0;
        let new_file = PyLance(&self.0.1).into_pyobject(py)?;

        let cls = namespace
            .getattr("DataReplacementGroup")
            .expect("Failed to get DataReplacementGroup class");
        cls.call1((fragment_id, new_file))
    }
}

const OFFSETS_SHAPE_ERR: &str = "DataOverlayFile.offsets must be an iterable of ints (dense coverage shared by every \
     field) or an iterable of per-field int iterables (sparse coverage)";

// Fragment ids are just a set: accept a `Bitmap` or any other iterable of ints
// (a `set`, `list`, ...) in whatever order it yields, since `RoaringBitmap`
// defines the canonical ascending, deduplicated order. Unlike
// `DataOverlayFile.offsets` below, a repeated fragment id means nothing here,
// so it collapses rather than being rejected.
fn extract_fragment_bitmap(ob: &Bound<'_, PyAny>) -> PyResult<RoaringBitmap> {
    if let Ok(bitmap) = ob.extract::<PyBitmap>() {
        return Ok((*bitmap.0).clone());
    }
    bitmap_from_iterable(ob)
}

// Add one covered offset, rejecting a repeat.
//
// Offsets map positionally to rows of the value file — the smallest covered
// offset to row 0, the next to row 1, and so on — so a repeated offset would
// shift every later offset onto the wrong row, producing wrong values with no
// error at read time. A `RoaringBitmap` is a set and would swallow the repeat,
// so it has to be caught on the way in.
fn insert_offset(offsets: &mut RoaringBitmap, item: &Bound<'_, PyAny>) -> PyResult<()> {
    let offset = value_from_py(item)?;
    if !offsets.insert(offset) {
        return Err(PyValueError::new_err(format!(
            "DataOverlayFile.offsets must not repeat an offset, but {offset} appears more than \
             once; each offset maps positionally to a row of the overlay's value file"
        )));
    }
    Ok(())
}

// Collect one field's covered offsets: a `Bitmap` (shared, not copied) or any
// iterable of ints.
fn extract_offsets(ob: &Bound<'_, PyAny>) -> PyResult<Arc<RoaringBitmap>> {
    if let Ok(bitmap) = ob.extract::<PyBitmap>() {
        // Already a set, so it cannot carry a repeat.
        return Ok(bitmap.0);
    }
    let mut offsets = RoaringBitmap::new();
    for item in ob
        .try_iter()
        .map_err(|_| PyValueError::new_err(OFFSETS_SHAPE_ERR))?
    {
        insert_offset(&mut offsets, &item?)?;
    }
    Ok(Arc::new(offsets))
}

// Resolve `offsets` into a dense (one coverage shared by every field) or
// sparse (one per field) `OverlayCoverage`, deciding by shape: a `Bitmap` or
// an iterable of ints is dense, an iterable of `Bitmap`s/int iterables is
// sparse.
//
// The items are drained into a `Vec` before the shape is decided, because
// `offsets` may be a one-shot iterable (a generator). Probing the dense shape
// by iterating and then re-iterating for the sparse shape would silently drop
// whatever the first pass consumed — committing truncated or empty coverage
// that only fails much later, at read time.
fn extract_coverage(offsets: &Bound<'_, PyAny>) -> PyResult<OverlayCoverage> {
    if let Ok(bitmap) = offsets.extract::<PyBitmap>() {
        return Ok(OverlayCoverage::Shared(bitmap.0));
    }
    let items = offsets
        .try_iter()
        .map_err(|_| PyValueError::new_err(OFFSETS_SHAPE_ERR))?
        .collect::<PyResult<Vec<_>>>()?;
    let Some(first) = items.first() else {
        // An empty iterable can't distinguish the two shapes; an empty dense
        // coverage and an empty sparse one describe the same (no) rows.
        return Ok(OverlayCoverage::Shared(Arc::new(RoaringBitmap::new())));
    };
    // The first item picks the shape, and every remaining item must match it —
    // a mixed iterable like `[0, [1]]` is a caller mistake, not a shape. Only
    // that mismatch is reported as a shape error; a bad offset within the
    // chosen shape keeps the error that names it.
    if is_int(first)? {
        let mut dense = RoaringBitmap::new();
        for item in &items {
            if !is_int(item)? {
                return Err(PyValueError::new_err(OFFSETS_SHAPE_ERR));
            }
            insert_offset(&mut dense, item)?;
        }
        Ok(OverlayCoverage::Shared(Arc::new(dense)))
    } else {
        let per_field = items
            .iter()
            .map(|item| {
                if is_int(item)? {
                    return Err(PyValueError::new_err(OFFSETS_SHAPE_ERR));
                }
                extract_offsets(item)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(OverlayCoverage::PerField(per_field))
    }
}

impl FromPyObject<'_, '_> for PyLance<DataOverlayFile> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let data_file = ob.getattr("data_file")?.extract::<PyLance<DataFile>>()?.0;
        let offsets = ob.getattr("offsets")?;

        let coverage = extract_coverage(&offsets)?;

        // Present (and preserved) when round-tripping an existing fragment's
        // overlays; None/0 when creating an overlay to commit, since the
        // DataOverlay commit stamps the effective version.
        let committed_version = ob
            .getattr("committed_version")?
            .extract::<Option<u64>>()?
            .unwrap_or(0);

        Ok(Self(DataOverlayFile {
            data_file,
            coverage,
            committed_version,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&DataOverlayFile> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .expect("Failed to import LanceOperation namespace");

        let data_file = PyLance(&self.0.data_file).into_pyobject(py)?;
        let cls = namespace
            .getattr("DataOverlayFile")
            .expect("Failed to get DataOverlayFile class");

        let committed_version = self.0.committed_version;

        // Mirror the read side: a dense overlay becomes a single Bitmap, a
        // sparse overlay a list of per-field Bitmaps.
        match &self.0.coverage {
            OverlayCoverage::Shared(bitmap) => {
                // `bitmap` is already an `Arc<RoaringBitmap>` — cloning it is a
                // cheap refcount bump, not a deep copy.
                let offsets = PyBitmap(bitmap.clone());
                cls.call1((data_file, offsets, committed_version))
            }
            OverlayCoverage::PerField(bitmaps) => {
                let offsets: Vec<PyBitmap> = bitmaps.iter().cloned().map(PyBitmap).collect();
                cls.call1((data_file, offsets, committed_version))
            }
        }
    }
}

impl FromPyObject<'_, '_> for PyLance<DataOverlayGroup> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let fragment_id = ob.getattr("fragment_id")?.extract::<u64>()?;
        let overlays = extract_vec(&ob.getattr("overlays")?)?;
        Ok(Self(DataOverlayGroup {
            fragment_id,
            overlays,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&DataOverlayGroup> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .expect("Failed to import LanceOperation namespace");

        let fragment_id = self.0.fragment_id;
        let overlays = export_vec(py, self.0.overlays.as_slice())?;

        let cls = namespace
            .getattr("DataOverlayGroup")
            .expect("Failed to get DataOverlayGroup class");
        cls.call1((fragment_id, overlays))
    }
}

/// Read-only view of the keys a merge-insert recorded as inserted.
///
/// Exact sets compare hashed keys, so a different key with the same hash also
/// matches. Bloom filters never report a recorded key as absent, but they can
/// report an absent key as present.
#[pyclass(
    name = "InsertedRowsFilter",
    module = "lance",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyInsertedRowsFilter {
    inner: KeyExistenceFilter,
}

#[pymethods]
impl PyInsertedRowsFilter {
    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (num_bits, number_of_items, probability) = match &self.inner.filter {
            FilterType::ExactSet(_) => (None, None, None),
            FilterType::Bloom {
                num_bits,
                number_of_items,
                probability,
                ..
            } => (Some(*num_bits), Some(*number_of_items), Some(*probability)),
        };
        let ctor = py
            .import("lance")?
            .getattr("InsertedRowsFilter")?
            .getattr("_from_state")?
            .unbind();
        let args = (
            self.inner.field_ids.clone(),
            self.kind(),
            self.payload(),
            num_bits,
            number_of_items,
            probability,
        )
            .into_pyobject(py)?
            .into_any()
            .unbind();
        Ok((ctor, args))
    }

    /// Reconstruct a filter from its complete transport state.
    #[staticmethod]
    fn _from_state(
        field_ids: Vec<i32>,
        kind: &str,
        payload: Vec<u8>,
        num_bits: Option<u32>,
        number_of_items: Option<u64>,
        probability: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: build_inserted_rows_filter(
                field_ids,
                kind,
                payload,
                num_bits,
                number_of_items,
                probability,
            )?,
        })
    }

    /// Field ids of the join key, in key order.
    #[getter]
    fn field_ids(&self) -> Vec<i32> {
        self.inner.field_ids.clone()
    }

    /// ``exact`` or ``bloom``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner.filter {
            FilterType::ExactSet(_) => "exact",
            FilterType::Bloom { .. } => "bloom",
        }
    }

    /// Exact sets store sorted little-endian key hashes. Bloom filters store
    /// the serialized bitset.
    #[getter]
    fn payload(&self) -> Vec<u8> {
        match &self.inner.filter {
            FilterType::ExactSet(hashes) => {
                let mut hashes: Vec<u64> = hashes.iter().copied().collect();
                hashes.sort_unstable();
                let mut bytes = Vec::with_capacity(hashes.len() * 8);
                for hash in hashes {
                    bytes.extend_from_slice(&hash.to_le_bytes());
                }
                bytes
            }
            FilterType::Bloom { bitmap, .. } => bitmap.clone(),
        }
    }

    /// Number of items the Bloom filter was sized for. ``None`` for exact sets.
    #[getter]
    fn number_of_items(&self) -> Option<u64> {
        match &self.inner.filter {
            FilterType::ExactSet(_) => None,
            FilterType::Bloom {
                number_of_items, ..
            } => Some(*number_of_items),
        }
    }

    /// Target false-positive probability of the Bloom filter. ``None`` for
    /// exact sets.
    #[getter]
    fn probability(&self) -> Option<f64> {
        match &self.inner.filter {
            FilterType::ExactSet(_) => None,
            FilterType::Bloom { probability, .. } => Some(*probability),
        }
    }

    /// Whether each row might have been inserted.
    ///
    /// `values` is a pyarrow Array (one key column), RecordBatch, or Table
    /// whose columns are in `field_ids` order. A null in any key column is
    /// reported as absent. Each column must have its key field's type: a
    /// float, time or decimal key of another width, unit or scale is reported
    /// as absent.
    fn might_contain(&self, values: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
        let columns = key_columns_from_pyarrow(values)?;
        self.inner.might_contain_columns(&columns).infer_error()
    }
}

fn key_columns_from_pyarrow(values: &Bound<'_, PyAny>) -> PyResult<Vec<ArrayRef>> {
    if values.hasattr("num_columns")? && values.hasattr("column")? {
        let num_columns: usize = values.getattr("num_columns")?.extract()?;
        let mut columns = Vec::with_capacity(num_columns);
        for index in 0..num_columns {
            let column = values.call_method1("column", (index,))?;
            let array = if column.hasattr("combine_chunks")? {
                column.call_method0("combine_chunks")?
            } else {
                column
            };
            columns.push(array_from_pyarrow(&array)?);
        }
        return Ok(columns);
    }
    Ok(vec![array_from_pyarrow(values)?])
}

fn array_from_pyarrow(values: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    let data = ArrayData::from_pyarrow_bound(values)?;
    Ok(make_array(data))
}

fn build_inserted_rows_filter(
    field_ids: Vec<i32>,
    kind: &str,
    payload: Vec<u8>,
    num_bits: Option<u32>,
    number_of_items: Option<u64>,
    probability: Option<f64>,
) -> PyResult<KeyExistenceFilter> {
    let filter = match kind {
        "exact" => {
            if !payload.len().is_multiple_of(8) {
                return Err(PyValueError::new_err(format!(
                    "exact inserted_rows_filter payload length must be a multiple of 8, got {}",
                    payload.len()
                )));
            }
            let mut hashes = HashSet::with_capacity(payload.len() / 8);
            for chunk in payload.as_chunks::<8>().0 {
                hashes.insert(u64::from_le_bytes(*chunk));
            }
            FilterType::ExactSet(hashes)
        }
        "bloom" => {
            if payload.is_empty() {
                return Err(PyValueError::new_err(
                    "bloom inserted_rows_filter payload must not be empty",
                ));
            }
            if !payload.len().is_multiple_of(32) {
                return Err(PyValueError::new_err(format!(
                    "bloom inserted_rows_filter payload length must be a multiple of 32 bytes, \
                     got {}",
                    payload.len()
                )));
            }
            let derived_num_bits = u32::try_from(payload.len())
                .ok()
                .and_then(|len| len.checked_mul(8))
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "bloom inserted_rows_filter payload is too large: {} bytes",
                        payload.len()
                    ))
                })?;
            FilterType::Bloom {
                num_bits: num_bits.unwrap_or(derived_num_bits),
                bitmap: payload,
                number_of_items: number_of_items.unwrap_or(BLOOM_FILTER_DEFAULT_NUMBER_OF_ITEMS),
                probability: probability.unwrap_or(BLOOM_FILTER_DEFAULT_PROBABILITY),
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "inserted_rows_filter kind must be 'exact' or 'bloom', got {other}"
            )));
        }
    };
    let filter = KeyExistenceFilter { field_ids, filter };
    filter.validate().infer_error()?;
    Ok(filter)
}

fn extract_inserted_rows_filter(ob: &Bound<'_, PyAny>) -> PyResult<KeyExistenceFilter> {
    if let Ok(filter) = ob.cast::<PyInsertedRowsFilter>() {
        let filter = filter.borrow().inner.clone();
        filter.validate().infer_error()?;
        return Ok(filter);
    }

    let field_ids: Vec<i32> = ob.getattr("field_ids")?.extract()?;
    let kind: String = ob.getattr("kind")?.extract()?;
    let payload: Vec<u8> = ob.getattr("payload")?.extract()?;
    let num_bits = match ob.getattr("num_bits") {
        Ok(value) if !value.is_none() => Some(value.extract::<u32>()?),
        _ => None,
    };
    let number_of_items = match ob.getattr("number_of_items") {
        Ok(value) if !value.is_none() => Some(value.extract::<u64>()?),
        _ => None,
    };
    let probability = match ob.getattr("probability") {
        Ok(value) if !value.is_none() => Some(value.extract::<f64>()?),
        _ => None,
    };
    build_inserted_rows_filter(
        field_ids,
        &kind,
        payload,
        num_bits,
        number_of_items,
        probability,
    )
}

fn import_compacted_sstables(values: &Bound<'_, PyAny>) -> PyResult<Vec<CompactedSsTable>> {
    if values.is_none() {
        return Ok(Vec::new());
    }
    let mut tables = Vec::new();
    for item in values.try_iter()? {
        let item = item?;
        let shard_id: String = item.getattr("shard_id")?.extract()?;
        let generation: u64 = item.getattr("generation")?.extract()?;
        let shard_id = uuid::Uuid::parse_str(&shard_id).map_err(|err| {
            PyValueError::new_err(format!(
                "compacted_sstables shard_id must be a UUID, got {shard_id}: {err}"
            ))
        })?;
        tables.push(CompactedSsTable::new(shard_id, generation));
    }
    Ok(tables)
}

fn export_compacted_sstables<'py>(
    py: Python<'py>,
    tables: &[CompactedSsTable],
) -> PyResult<Bound<'py, PyAny>> {
    let cls = py.import("lance.mem_wal")?.getattr("CompactedSsTable")?;
    let mut items = Vec::with_capacity(tables.len());
    for table in tables {
        items.push(cls.call1((table.shard_id.to_string(), table.generation))?);
    }
    Ok(PyList::new(py, items)?.into_any())
}

impl FromPyObject<'_, '_> for PyLance<Operation> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        match class_name(&ob)?.as_str() {
            "Overwrite" => {
                let schema = extract_schema(&ob.getattr("new_schema")?)?;

                let fragments = extract_vec(&ob.getattr("fragments")?)?;

                let initial_bases = ob
                    .getattr("initial_bases")
                    .ok()
                    .and_then(|attr| attr.extract::<Option<Vec<DatasetBasePath>>>().ok())
                    .flatten()
                    .map(|py_bases| {
                        py_bases
                            .into_iter()
                            .map(BasePath::from)
                            .collect::<Vec<BasePath>>()
                    });

                let op = Operation::Overwrite {
                    schema,
                    fragments,
                    config_upsert_values: None,
                    initial_bases,
                };
                Ok(Self(op))
            }
            "Append" => {
                let fragments = extract_vec(&ob.getattr("fragments")?)?;
                let op = Operation::Append { fragments };
                Ok(Self(op))
            }
            "Delete" => {
                let updated_fragments = extract_vec(&ob.getattr("updated_fragments")?)?;
                let deleted_fragment_ids = ob.getattr("deleted_fragment_ids")?.extract()?;
                let predicate = ob.getattr("predicate")?.extract()?;

                let op = Operation::Delete {
                    updated_fragments,
                    deleted_fragment_ids,
                    predicate,
                };
                Ok(Self(op))
            }
            "Update" => {
                let removed_fragment_ids = ob.getattr("removed_fragment_ids")?.extract()?;

                let updated_fragments = extract_vec(&ob.getattr("updated_fragments")?)?;

                let new_fragments = extract_vec(&ob.getattr("new_fragments")?)?;

                let fields_modified = ob.getattr("fields_modified")?.extract()?;

                let fields_for_preserving_frag_bitmap =
                    ob.getattr("fields_for_preserving_frag_bitmap")?.extract()?;
                let mode: String = ob.getattr("update_mode")?.extract()?;
                let update_mode = match mode.as_str() {
                    "" => None,
                    "rewrite_rows" => Some(UpdateMode::RewriteRows),
                    "rewrite_columns" => Some(UpdateMode::RewriteColumns),
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "Invalid update_mode {mode:?}, expected \"\", \"rewrite_rows\" or \"rewrite_columns\""
                        )));
                    }
                };

                // Absent on objects predating the field.
                let updated_fragment_offsets = ob
                    .getattr("updated_fragment_offsets")
                    .ok()
                    .map(|v| v.extract::<Option<HashMap<u64, Vec<u8>>>>())
                    .transpose()?
                    .flatten()
                    .map(|offsets| {
                        offsets
                            .into_iter()
                            .map(|(frag_id, bytes)| {
                                RoaringBitmap::deserialize_from(&bytes[..])
                                    .map(|bitmap| (frag_id, bitmap))
                                    .map_err(|e| {
                                        PyValueError::new_err(format!(
                                            "updated_fragment_offsets[{frag_id}]: invalid \
                                             portable RoaringBitmap bytes: {e}"
                                        ))
                                    })
                            })
                            .collect::<PyResult<HashMap<_, _>>>()
                    })
                    .transpose()?
                    .map(UpdatedFragmentOffsets);

                let inserted_rows_filter = ob
                    .getattr("inserted_rows_filter")
                    .ok()
                    .filter(|value| !value.is_none())
                    .map(|value| extract_inserted_rows_filter(&value))
                    .transpose()?;

                let compacted_sstables = match ob.getattr("compacted_sstables") {
                    Ok(value) => import_compacted_sstables(&value)?,
                    Err(_) => Vec::new(),
                };

                let mem_wal_dir_id: Option<String> = ob.getattr("mem_wal_dir_id")?.extract()?;

                let op = Operation::Update {
                    removed_fragment_ids,
                    updated_fragments,
                    new_fragments,
                    fields_modified,
                    compacted_sstables,
                    mem_wal_dir_id,
                    fields_for_preserving_frag_bitmap,
                    update_mode,
                    inserted_rows_filter,
                    updated_fragment_offsets,
                };
                Ok(Self(op))
            }
            "Merge" => {
                let schema = extract_schema(&ob.getattr("schema")?)?;

                let fragments = ob
                    .getattr("fragments")?
                    .extract::<Vec<PyLance<Fragment>>>()?;
                let fragments = fragments.into_iter().map(|f| f.0).collect();

                // Absent on objects predating the field: no assertion, which
                // conservatively conflicts.
                let preserves_nullability = ob
                    .getattr("preserves_nullability")
                    .and_then(|v| v.extract())
                    .unwrap_or(false);

                let op = Operation::Merge {
                    schema,
                    fragments,
                    preserves_nullability,
                };
                Ok(Self(op))
            }
            "MergeDelta" => {
                let schema = extract_schema(&ob.getattr("schema")?)?;

                let fragments = ob
                    .getattr("fragments")?
                    .extract::<Vec<PyLance<Fragment>>>()?;
                let fragments = fragments.into_iter().map(|f| f.0).collect();

                // Absent on objects predating the field: no assertion, which
                // conservatively conflicts.
                let preserves_nullability = ob
                    .getattr("preserves_nullability")
                    .and_then(|v| v.extract())
                    .unwrap_or(false);

                let op = Operation::MergeDelta {
                    schema,
                    fragments,
                    preserves_nullability,
                };
                Ok(Self(op))
            }
            "Restore" => {
                let version = ob.getattr("version")?.extract()?;
                let op = Operation::Restore { version };
                Ok(Self(op))
            }
            "Clone" => {
                let is_shallow = ob.getattr("is_shallow")?.extract()?;
                let ref_name = ob.getattr("ref_name")?.extract()?;
                let ref_version = ob.getattr("ref_version")?.extract()?;
                let ref_path = ob.getattr("ref_path")?.extract()?;
                let branch_name = ob.getattr("branch_name")?.extract()?;
                let op = Operation::Clone {
                    is_shallow,
                    ref_name,
                    ref_version,
                    ref_path,
                    branch_name,
                };
                Ok(Self(op))
            }
            "Rewrite" => {
                let groups = extract_vec(&ob.getattr("groups")?)?;
                let rewritten_indices = extract_vec(&ob.getattr("rewritten_indices")?)?;
                let frag_reuse_index = match ob.getattr("frag_reuse_index") {
                    Ok(value) if !value.is_none() => {
                        Some(value.extract::<PyLance<IndexMetadata>>()?.0)
                    }
                    _ => None,
                };
                let op = Operation::Rewrite {
                    groups,
                    rewritten_indices,
                    frag_reuse_index,
                };
                Ok(Self(op))
            }
            "CreateIndex" => {
                let new_indices_py = ob.getattr("new_indices")?;
                let removed_indices_py = ob.getattr("removed_indices")?;

                let new_indices = extract_vec(&new_indices_py)?;
                let removed_indices = extract_vec(&removed_indices_py)?;

                let op = Operation::CreateIndex {
                    new_indices,
                    removed_indices,
                };
                Ok(Self(op))
            }
            "DataReplacement" => {
                let replacements = extract_vec(&ob.getattr("replacements")?)?;
                let data_change = ob.getattr("data_change")?.extract::<bool>()?;

                let op = Operation::DataReplacement {
                    replacements,
                    data_change,
                };

                Ok(Self(op))
            }
            "DataOverlay" => {
                let groups = extract_vec(&ob.getattr("groups")?)?;

                let op = Operation::DataOverlay { groups };

                Ok(Self(op))
            }
            "Project" => {
                let schema = extract_schema(&ob.getattr("schema")?)?;
                // Absent on objects predating the field: no assertion, which
                // conservatively conflicts.
                let preserves_nullability = ob
                    .getattr("preserves_nullability")
                    .and_then(|v| v.extract())
                    .unwrap_or(false);

                let op = Operation::Project {
                    schema,
                    preserves_nullability,
                };
                Ok(Self(op))
            }
            "UpdateConfig" => {
                let config_updates = extract_update_map(&ob.getattr("config_updates")?)?;
                let table_metadata_updates =
                    extract_update_map(&ob.getattr("table_metadata_updates")?)?;
                let schema_metadata_updates =
                    extract_update_map(&ob.getattr("schema_metadata_updates")?)?;

                // Extract field_metadata_updates
                let field_metadata_updates_py = ob.getattr("field_metadata_updates")?;
                let mut field_metadata_updates = HashMap::new();

                if !field_metadata_updates_py.is_none()
                    && let Ok(items) = field_metadata_updates_py.call_method0("items")
                {
                    for item in items.try_iter()? {
                        let item = item?;
                        // Extract as a tuple and then get individual elements
                        let tuple = item.cast::<pyo3::types::PyTuple>()?;
                        let field_id = tuple.get_item(0)?.extract::<i32>()?;
                        let update_map = tuple.get_item(1)?;
                        if let Some(map) = extract_update_map(&update_map)? {
                            field_metadata_updates.insert(field_id, map);
                        }
                    }
                }

                let op = Operation::UpdateConfig {
                    config_updates,
                    table_metadata_updates,
                    schema_metadata_updates,
                    field_metadata_updates,
                };
                Ok(Self(op))
            }
            "UpdateMemWalState" => {
                let compacted_sstables = match ob.getattr("compacted_sstables") {
                    Ok(value) => import_compacted_sstables(&value)?,
                    Err(_) => Vec::new(),
                };
                let dir_id: String = ob.getattr("dir_id")?.extract()?;
                Ok(Self(Operation::UpdateMemWalState {
                    compacted_sstables,
                    dir_id,
                }))
            }
            unsupported => Err(PyValueError::new_err(format!(
                "Unsupported operation: {unsupported}",
            ))),
        }
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&Operation> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .expect("Failed to import LanceOperation namespace");

        match self.0 {
            Operation::Append { fragments } => {
                let fragments = export_vec(py, fragments.as_slice())?;
                let cls = namespace
                    .getattr("Append")
                    .expect("Failed to get Append class");
                cls.call1((fragments,))
            }
            Operation::Overwrite {
                fragments,
                schema,
                initial_bases,
                ..
            } => {
                let fragments_py = export_vec(py, fragments.as_slice())?;

                let schema_py = LanceSchema(schema.clone());

                let cls = namespace
                    .getattr("Overwrite")
                    .expect("Failed to get Overwrite class");

                let initial_bases_py = if let Some(bases) = initial_bases {
                    use crate::dataset::base_path::DatasetBasePath;
                    // Convert each Rust BasePath to a Python DatasetBasePath object
                    let bases_py: Vec<DatasetBasePath> = bases
                        .iter()
                        .map(|bp| DatasetBasePath::from(bp.clone()))
                        .collect();
                    pyo3::types::PyList::new(py, bases_py)?.into_any()
                } else {
                    py.None().into_bound(py)
                };

                cls.call1((schema_py, fragments_py, initial_bases_py))
            }
            Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments,
                fields_modified,
                fields_for_preserving_frag_bitmap,
                update_mode,
                updated_fragment_offsets,
                compacted_sstables,
                mem_wal_dir_id,
                inserted_rows_filter,
                ..
            } => {
                let removed_fragment_ids = removed_fragment_ids.into_pyobject(py)?;
                let updated_fragments = export_vec(py, updated_fragments.as_slice())?;
                let new_fragments = export_vec(py, new_fragments.as_slice())?;
                let fields_modified = fields_modified.into_pyobject(py)?;
                let fields_for_preserving_frag_bitmap =
                    fields_for_preserving_frag_bitmap.into_pyobject(py)?;
                let update_mode = match update_mode {
                    Some(mode) => match mode {
                        lance::dataset::transaction::UpdateMode::RewriteRows => "rewrite_rows",
                        lance::dataset::transaction::UpdateMode::RewriteColumns => {
                            "rewrite_columns"
                        }
                    },
                    None => "rewrite_rows",
                };
                let updated_fragment_offsets =
                    updated_fragment_offsets
                        .as_ref()
                        .map(|UpdatedFragmentOffsets(offsets)| {
                            offsets
                                .iter()
                                .map(|(frag_id, bitmap)| {
                                    let mut buf = Vec::with_capacity(bitmap.serialized_size());
                                    bitmap
                                        .serialize_into(&mut buf)
                                        .expect("RoaringBitmap serialization cannot fail");
                                    (*frag_id, buf)
                                })
                                .collect::<HashMap<u64, Vec<u8>>>()
                        });
                let compacted_sstables = export_compacted_sstables(py, compacted_sstables)?;
                let inserted_rows_filter = match inserted_rows_filter {
                    Some(filter) => Py::new(
                        py,
                        PyInsertedRowsFilter {
                            inner: filter.clone(),
                        },
                    )?
                    .into_bound(py)
                    .into_any(),
                    None => py.None().into_bound(py),
                };
                let cls = namespace
                    .getattr("Update")
                    .expect("Failed to get Update class");
                cls.call1((
                    removed_fragment_ids,
                    updated_fragments,
                    new_fragments,
                    fields_modified,
                    fields_for_preserving_frag_bitmap,
                    update_mode,
                    updated_fragment_offsets,
                    compacted_sstables,
                    mem_wal_dir_id,
                    inserted_rows_filter,
                ))
            }
            Operation::DataReplacement {
                replacements,
                data_change,
            } => {
                let replacements = export_vec(py, replacements.as_slice())?;
                let cls = namespace
                    .getattr("DataReplacement")
                    .expect("Failed to get DataReplacement class");
                cls.call1((replacements, *data_change))
            }
            Operation::DataOverlay { groups } => {
                let groups = export_vec(py, groups.as_slice())?;
                let cls = namespace
                    .getattr("DataOverlay")
                    .expect("Failed to get DataOverlay class");
                cls.call1((groups,))
            }
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                predicate,
            } => {
                let updated_fragments = export_vec(py, updated_fragments.as_slice())?;
                let deleted_fragment_ids = deleted_fragment_ids.into_pyobject(py)?;
                let cls = namespace
                    .getattr("Delete")
                    .expect("Failed to get Delete class");
                cls.call1((updated_fragments, deleted_fragment_ids, predicate))
            }
            Operation::Merge {
                fragments,
                schema,
                preserves_nullability,
            } => {
                let fragments_py = export_vec(py, fragments.as_slice())?;
                let schema_py = LanceSchema(schema.clone());
                let cls = namespace
                    .getattr("Merge")
                    .expect("Failed to get Merge class");
                cls.call1((fragments_py, schema_py, *preserves_nullability))
            }
            Operation::MergeDelta {
                fragments,
                schema,
                preserves_nullability,
            } => {
                let fragments_py = export_vec(py, fragments.as_slice())?;
                let schema_py = LanceSchema(schema.clone());
                let cls = namespace
                    .getattr("MergeDelta")
                    .expect("Failed to get MergeDelta class");
                cls.call1((fragments_py, schema_py, *preserves_nullability))
            }
            Operation::Restore { version } => {
                let cls = namespace
                    .getattr("Restore")
                    .expect("Failed to get Restore class");
                cls.call1((version,))
            }
            Operation::Clone {
                is_shallow,
                ref_name,
                ref_version,
                ref_path,
                branch_name,
            } => {
                let cls = namespace
                    .getattr("Clone")
                    .expect("Failed to get Clone class");
                cls.call1((is_shallow, ref_name, ref_version, ref_path, branch_name))
            }
            Operation::Rewrite {
                groups,
                rewritten_indices,
                frag_reuse_index,
            } => {
                let groups_py = export_vec(py, groups.as_slice())?;
                let rewritten_indices_py = export_vec(py, rewritten_indices.as_slice())?;
                let frag_reuse_index = match frag_reuse_index {
                    Some(index) => PyLance(index).into_pyobject(py)?.into_any(),
                    None => py.None().into_bound(py),
                };
                let cls = namespace
                    .getattr("Rewrite")
                    .expect("Failed to get Rewrite class");
                cls.call1((groups_py, rewritten_indices_py, frag_reuse_index))
            }
            Operation::CreateIndex {
                new_indices,
                removed_indices,
                ..
            } => {
                let new_indices_py = export_vec(py, new_indices.as_slice())?;
                let removed_indices_py = export_vec(py, removed_indices.as_slice())?;

                let cls = namespace
                    .getattr("CreateIndex")
                    .expect("Failed to get CreateIndex class");
                cls.call1((new_indices_py, removed_indices_py))
            }
            Operation::Project {
                schema,
                preserves_nullability,
            } => {
                let schema_py = LanceSchema(schema.clone());
                let cls = namespace
                    .getattr("Project")
                    .expect("Failed to get Project class");
                cls.call1((schema_py, *preserves_nullability))
            }
            Operation::ReserveFragments { num_fragments } => {
                if let Ok(cls) = namespace.getattr("ReserveFragments") {
                    cls.call1((num_fragments,))
                } else {
                    let base_op = namespace.getattr("BaseOperation")?;
                    base_op.call0()
                }
            }
            Operation::UpdateConfig {
                config_updates,
                table_metadata_updates,
                schema_metadata_updates,
                field_metadata_updates,
            } => {
                if let Ok(cls) = namespace.getattr("UpdateConfig") {
                    let config = export_update_map(py, config_updates)?;
                    let table_meta = export_update_map(py, table_metadata_updates)?;
                    let schema_meta = export_update_map(py, schema_metadata_updates)?;

                    // Export field_metadata_updates
                    let field_meta = if field_metadata_updates.is_empty() {
                        py.None()
                    } else {
                        let dict = pyo3::types::PyDict::new(py);
                        for (field_id, update_map) in field_metadata_updates {
                            let map_obj = export_update_map(py, &Some(update_map.clone()))?;
                            dict.set_item(field_id, map_obj)?;
                        }
                        dict.into()
                    };

                    cls.call1((config, table_meta, schema_meta, field_meta))
                } else {
                    let base_op = namespace.getattr("BaseOperation")?;
                    base_op.call0()
                }
            }
            Operation::UpdateBases { new_bases } => {
                if let Ok(cls) = namespace.getattr("UpdateBases") {
                    use crate::dataset::base_path::DatasetBasePath;
                    let new_bases_py: Vec<DatasetBasePath> = new_bases
                        .iter()
                        .map(|bp| DatasetBasePath::from(bp.clone()))
                        .collect();
                    let new_bases_list = pyo3::types::PyList::new(py, new_bases_py)?;
                    cls.call1((new_bases_list,))
                } else {
                    let base_op = namespace.getattr("BaseOperation")?;
                    base_op.call0()
                }
            }
            Operation::UpdateMemWalState {
                compacted_sstables,
                dir_id,
            } => {
                let compacted_sstables = export_compacted_sstables(py, compacted_sstables)?;
                let cls = namespace
                    .getattr("UpdateMemWalState")
                    .expect("Failed to get UpdateMemWalState class");
                cls.call1((compacted_sstables, dir_id))
            }
            unsupported => Err(PyValueError::new_err(format!(
                "Unsupported operation: {}",
                unsupported.name()
            ))),
        }
    }
}

impl FromPyObject<'_, '_> for PyLance<Transaction> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let read_version = ob.getattr("read_version")?.extract()?;
        let uuid = ob.getattr("uuid")?.extract()?;
        let operation = ob.getattr("operation")?.extract::<PyLance<Operation>>()?.0;
        let transaction_properties = ob
            .getattr("transaction_properties")?
            .extract::<Option<HashMap<String, String>>>()?
            .filter(|map| !map.is_empty())
            .map(Arc::new);
        let tag = match ob.getattr("tag") {
            Ok(value) if !value.is_none() => Some(value.extract()?),
            _ => None,
        };
        Ok(Self(Transaction {
            read_version,
            uuid,
            operation,
            tag,
            transaction_properties,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&Transaction> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let namespace = py
            .import(intern!(py, "lance"))
            .expect("Failed to import lance module");

        let read_version = self.0.read_version;
        let uuid = &self.0.uuid;
        let operation = PyLance(&self.0.operation).into_pyobject(py)?;

        let cls = namespace
            .getattr("Transaction")
            .expect("Failed to get Transaction class");

        let py_transaction = cls.call1((read_version, operation, uuid))?;

        if let Some(transaction_properties_arc) = &self.0.transaction_properties {
            let py_dict = transaction_properties_arc.as_ref().into_pyobject(py)?;
            py_transaction.setattr("transaction_properties", py_dict)?;
        }
        if let Some(tag) = &self.0.tag {
            py_transaction.setattr("tag", tag)?;
        }
        // Unwrap due to infallible
        Ok(py_transaction.into_pyobject(py).unwrap())
    }
}

impl<'py> IntoPyObject<'py> for PyLance<Transaction> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyLance(&self.0).into_pyobject(py)
    }
}

impl FromPyObject<'_, '_> for PyLance<RewriteGroup> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        Ok(Self(RewriteGroup {
            old_fragments: extract_vec(&ob.getattr("old_fragments")?)?,
            new_fragments: extract_vec(&ob.getattr("new_fragments")?)?,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&RewriteGroup> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let cls = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .and_then(|cls| cls.getattr(intern!(py, "RewriteGroup")))
            .expect("Failed to get RewriteGroup class");

        let old_fragments = export_vec(py, self.0.old_fragments.as_slice())?;
        let new_fragments = export_vec(py, self.0.new_fragments.as_slice())?;

        cls.call1((old_fragments, new_fragments))
    }
}

impl FromPyObject<'_, '_> for PyLance<RewrittenIndex> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let old_id: String = ob.getattr("old_id")?.extract()?;
        let new_id: String = ob.getattr("new_id")?.extract()?;
        let old_id = Uuid::parse_str(&old_id)
            .map_err(|e| PyValueError::new_err(format!("Failed to parse UUID: {}", e)))?;
        let new_id = Uuid::parse_str(&new_id)
            .map_err(|e| PyValueError::new_err(format!("Failed to parse UUID: {}", e)))?;
        let new_details_type_url: String = ob.getattr("new_details_type_url")?.extract()?;
        let new_details_value: Vec<u8> = ob.getattr("new_details_value")?.extract()?;
        let new_index_version: u32 = ob.getattr("new_index_version")?.extract()?;
        Ok(Self(RewrittenIndex {
            old_id,
            new_id,
            new_index_details: prost_types::Any {
                type_url: new_details_type_url,
                value: new_details_value,
            },
            new_index_version,
            new_index_files: None,
            new_minor_version: None,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&RewrittenIndex> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let cls = py
            .import(intern!(py, "lance"))
            .and_then(|module| module.getattr(intern!(py, "LanceOperation")))
            .and_then(|cls| cls.getattr(intern!(py, "RewrittenIndex")))
            .expect("Failed to get RewrittenIndex class");

        let old_id = self.0.old_id.to_string();
        let new_id = self.0.new_id.to_string();
        let new_details_type_url = self.0.new_index_details.type_url.clone();
        let new_details_value = PyBytes::new(py, &self.0.new_index_details.value);
        let new_index_version = self.0.new_index_version;
        cls.call1((
            old_id,
            new_id,
            new_details_type_url,
            new_details_value,
            new_index_version,
        ))
    }
}

fn extract_update_map(ob: &Bound<'_, PyAny>) -> PyResult<Option<UpdateMap>> {
    if ob.is_none() {
        return Ok(None);
    }

    let updates_dict = ob.getattr("updates")?;
    let replace = ob.getattr("replace")?.extract::<bool>()?;

    let mut entries = Vec::new();
    if let Ok(items) = updates_dict.call_method0("items") {
        for item in items.try_iter()? {
            let item = item?;
            let tuple = item.extract::<(String, Option<String>)>()?;
            entries.push(UpdateMapEntry {
                key: tuple.0,
                value: tuple.1,
            });
        }
    }

    Ok(Some(UpdateMap {
        update_entries: entries,
        replace,
    }))
}

fn export_update_map(py: Python<'_>, update_map: &Option<UpdateMap>) -> PyResult<Py<PyAny>> {
    match update_map {
        None => Ok(py.None()),
        Some(map) => {
            let lance_module = py.import(intern!(py, "lance"))?;
            let lance_op = lance_module.getattr(intern!(py, "LanceOperation"))?;
            let update_map_cls = lance_op.getattr(intern!(py, "UpdateMap"))?;

            let dict = pyo3::types::PyDict::new(py);
            for entry in &map.update_entries {
                dict.set_item(&entry.key, &entry.value)?;
            }

            update_map_cls
                .call1((dict, map.replace))
                .map(|obj| obj.into())
        }
    }
}

fn extract_schema(schema: &Bound<'_, PyAny>) -> PyResult<Schema> {
    match schema.cast::<LanceSchema>() {
        Ok(schema) => Ok(schema.borrow().0.clone()),
        Err(_) => {
            let arrow_schema = schema.extract::<PyArrowType<ArrowSchema>>()?.0;
            convert_schema(&arrow_schema)
        }
    }
}

fn convert_schema(arrow_schema: &ArrowSchema) -> PyResult<Schema> {
    let fields = arrow_schema
        .fields
        .iter()
        .map(|field| Field::try_from(field.as_ref()))
        .collect::<lance_core::Result<_>>()
        .map_err(|e| {
            PyValueError::new_err(format!(
                "Failed to convert Arrow schema to Lance schema: {e}"
            ))
        })?;
    Ok(Schema {
        fields,
        metadata: arrow_schema.metadata.clone(),
    })
}
