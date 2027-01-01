// Copyright 2024 Lance Developers.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::fmt::Write as _;
use std::num::NonZero;
use std::sync::Arc;

use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::{FromPyArrow, PyArrowType, ToPyArrow};
use arrow_array::{RecordBatch, RecordBatchReader, downcast_integer_array, make_array};
use arrow_data::ArrayData;
use futures::TryFutureExt;
use lance::Error;
use lance::dataset::fragment::FragmentAddColumnsCleanup as LanceFragmentAddColumnsCleanup;
use lance::dataset::fragment::{FileFragment as LanceFragment, FragmentUpdateColumnsResult};
use lance::dataset::scanner::{ColumnOrdering, MaterializationStyle};
use lance::dataset::transaction::{DataOverlayGroup, Operation, Transaction};
use lance::dataset::{
    InsertBuilder, NewColumnTransform, OverlayWriter as LanceOverlayWriter, UpdateJoinOptions,
    UpdateJoinStrategy, WriteParams,
};
use lance_core::datatypes::BlobHandling;
use lance_core::is_system_column;
use lance_io::storage::Path;
use lance_io::utils::CachedFileSize;
use lance_table::format::overlay::DataOverlayFile;
use lance_table::format::{
    DataFile, DeletionFile, DeletionFileType, Fragment, RowDatasetVersionMeta, RowIdMeta,
};
use lance_table::io::deletion::deletion_file_path;
use pyo3::basic::CompareOp;
use pyo3::types::{PyList, PyTuple};
use pyo3::{exceptions::*, types::PyDict};
use pyo3::{intern, prelude::*};
use roaring::RoaringBitmap;
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::Mutex;

use crate::dataset::write::{PyWriteDest, get_write_params, transforms_from_python};
use crate::error::PythonErrorExt;
use crate::rowids::{ArrowPositions, arrow_positions};
use crate::schema::{LanceSchema, logical_schema_from_lance};
use crate::utils::{PyLance, export_vec, extract_vec};
use crate::{Dataset, Scanner, rt};

type UpdateColumnsResult = (PyLance<Fragment>, Vec<u32>, Option<Vec<u8>>);

fn update_columns_result(
    result: FragmentUpdateColumnsResult,
    with_offsets: bool,
) -> PyResult<UpdateColumnsResult> {
    let matched_offsets = if with_offsets {
        let mut buf = Vec::with_capacity(result.matched_offsets.serialized_size());
        result
            .matched_offsets
            .serialize_into(&mut buf)
            .map_err(|err| {
                PyIOError::new_err(format!("Failed to serialize matched row offsets: {err}"))
            })?;
        Some(buf)
    } else {
        None
    };
    Ok((
        PyLance(result.fragment),
        result.fields_modified,
        matched_offsets,
    ))
}

#[pyclass(name = "_Fragment", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct FileFragment {
    fragment: LanceFragment,
}

#[pyclass(name = "FragmentAddColumnsCleanup", module = "_lib")]
pub struct FragmentAddColumnsCleanup {
    cleanup: Option<LanceFragmentAddColumnsCleanup>,
}

type PyFragmentAddColumnsResult = (PyLance<Fragment>, LanceSchema, FragmentAddColumnsCleanup);

#[pymethods]
impl FragmentAddColumnsCleanup {
    /// Remove the files staged by a fragment-level add-columns operation.
    ///
    /// This is intentionally explicit: call it only after establishing that
    /// the outer merge commit did not land.
    fn cleanup(&mut self) -> PyResult<()> {
        let Some(cleanup) = self.cleanup.take() else {
            return Ok(());
        };
        rt().spawn(None, async move {
            cleanup.cleanup().await;
            Ok::<(), Error>(())
        })?
        .infer_error()
    }
}

impl FileFragment {
    pub fn new(frag: LanceFragment) -> Self {
        Self { fragment: frag }
    }

    fn add_columns_with_cleanup_inner(
        &self,
        transforms: NewColumnTransform,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> PyResult<PyFragmentAddColumnsResult> {
        let fragment = self.fragment.clone();
        let result = rt()
            .spawn(None, async move {
                fragment
                    .add_columns_with_cleanup(transforms, read_columns, batch_size)
                    .await
            })?
            .infer_error()?;

        Ok((
            PyLance(result.fragment),
            LanceSchema(result.schema),
            FragmentAddColumnsCleanup {
                cleanup: Some(result.cleanup),
            },
        ))
    }
}

// Keep the original argument conversions as fallbacks. FileFragment accepts
// u64 positions and checks their bounds after extracting the columns, whereas
// FragmentSession extracts u32 directly. This affects which exception wins.
enum FragmentIndices {
    Offsets(Vec<u32>),
    Positions(Vec<u64>),
}

fn extract_fragment_indices(ob: &Bound<'_, PyAny>) -> PyResult<FragmentIndices> {
    match arrow_fragment_offsets(ob)? {
        Some(offsets) => Ok(FragmentIndices::Offsets(offsets)),
        None => ob.extract().map(FragmentIndices::Positions),
    }
}

fn extract_session_offsets(ob: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    match arrow_fragment_offsets(ob)? {
        Some(offsets) => Ok(offsets),
        None => ob.extract(),
    }
}

/// Read integer buffers directly into the final offset vector. On invalid
/// values let PyO3 report the original first failing scalar.
fn arrow_fragment_offsets(ob: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u32>>> {
    let Some(input) = arrow_positions(ob)? else {
        return Ok(None);
    };
    let len = ob.len()?;
    // Importing a buffer costs more than extracting a few scalars. Keep
    // tiny inputs on the original path instead of coalescing chunks, which
    // would copy the entire input even if an early offset is invalid.
    let chunks = match input {
        ArrowPositions::Array => 1,
        ArrowPositions::Chunked => ob.getattr("num_chunks")?.extract::<usize>()?,
    };
    if chunks == 0 || len / chunks < 8 {
        return Ok(None);
    }
    // Older PyArrow integers lack __index__. Probe before allocating so we
    // also preserve the cheap failure path for an invalid first offset.
    if ob.get_item(0)?.extract::<u32>().is_err() {
        return Ok(None);
    }

    fn append_values<T: Copy + TryInto<u32>>(offsets: &mut Vec<u32>, values: &[T]) -> bool {
        for &value in values {
            let Ok(offset) = value.try_into() else {
                return false;
            };
            offsets.push(offset);
        }
        true
    }

    let mut offsets = Vec::with_capacity(len);
    let mut append = |chunk: &Bound<'_, PyAny>| -> PyResult<bool> {
        let mut data = ArrayData::from_pyarrow_bound(chunk)?;
        if data.null_count() != 0 {
            return Ok(false);
        }
        // A sliced foreign buffer may be under-aligned for a typed array.
        data.align_buffers();
        let array = make_array(data);
        let array = array.as_ref();
        downcast_integer_array!(
            array => Ok(append_values(&mut offsets, array.values())),
            _ => Ok(false)
        )
    };
    match input {
        ArrowPositions::Array => {
            if !append(ob)? {
                return Ok(None);
            }
        }
        ArrowPositions::Chunked => {
            for chunk in ob.call_method0("iterchunks")?.try_iter()? {
                if !append(&chunk?)? {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(offsets))
}

#[pymethods]
impl FileFragment {
    fn __repr__(&self) -> PyResult<String> {
        let mut s = String::new();
        write!(
            s,
            "LanceFileFragment(id={}, data_files=[",
            self.fragment.id()
        )
        .unwrap();
        let file_path = self
            .fragment
            .metadata()
            .files
            .iter()
            .map(|f| format!("'{}'", f.path))
            .collect::<Vec<_>>()
            .join(", ");
        write!(s, "{}]", file_path).unwrap();
        if let Some(deletion) = self
            .fragment
            .metadata()
            .deletion_file
            .as_ref()
            .filter(|deletion| !deletion.is_inline())
        {
            let path = deletion_file_path(&Default::default(), self.id() as u64, deletion);
            write!(s, ", deletion_file='{}'", path).unwrap();
        }
        write!(s, ")").unwrap();
        Ok(s)
    }

    #[staticmethod]
    #[pyo3(signature = (filename, dataset, fragment_id))]
    fn create_from_file(
        filename: &str,
        dataset: &Dataset,
        fragment_id: usize,
    ) -> PyResult<PyLance<Fragment>> {
        let metadata = rt().block_on(None, async {
            LanceFragment::create_from_file(filename, dataset.ds.as_ref(), fragment_id, None)
                .await
                .map_err(|err| PyIOError::new_err(err.to_string()))
        })??;
        Ok(PyLance(metadata))
    }

    #[staticmethod]
    #[pyo3(signature = (dataset, path, base_id=None))]
    fn create_data_file(
        dataset: &Dataset,
        path: &str,
        base_id: Option<u32>,
    ) -> PyResult<PyLance<DataFile>> {
        let ds = dataset.ds.clone();
        let data_file = rt()
            .block_on(None, ds.create_data_file(path, base_id))?
            .infer_error()?;
        Ok(PyLance(data_file))
    }

    #[staticmethod]
    #[pyo3(signature = (dataset_uri, fragment_id, reader, **kwargs))]
    fn create(
        dataset_uri: &str,
        fragment_id: Option<usize>,
        reader: &Bound<PyAny>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyLance<Fragment>> {
        let params = if let Some(kw_params) = kwargs {
            get_write_params(kw_params, dataset_uri)?
        } else {
            None
        };

        let batches = convert_reader(reader)?;

        reader.py().detach(|| {
            rt().runtime.block_on(async move {
                let metadata =
                    LanceFragment::create(dataset_uri, fragment_id.unwrap_or(0), batches, params)
                        .await
                        .map_err(|err| PyIOError::new_err(err.to_string()))?;

                Ok(PyLance(metadata))
            })
        })
    }

    fn id(&self) -> usize {
        self.fragment.id()
    }

    pub fn metadata(&self) -> PyLance<Fragment> {
        PyLance(self.fragment.metadata().clone())
    }

    #[pyo3(signature=(filter=None))]
    fn count_rows(&self, filter: Option<String>) -> PyResult<usize> {
        rt().block_on(None, self.fragment.count_rows(filter))?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    /// On-disk bytes for each current-schema field, as ``(field_id, bytes)``
    /// sorted by field id.
    ///
    /// Fields with no bytes in this fragment are included as ``0``. Dropped
    /// ids and tombstoned slots are omitted. A field stored in more than one
    /// data file is reported once, with the sizes added together.
    fn storage_stats(&self) -> PyResult<Vec<(u32, u64)>> {
        // Release the GIL before waiting. A Python namespace refreshes expired
        // credentials on a worker via `Python::attach`; holding the GIL here
        // deadlocks that refresh and the call never returns.
        rt().block_on(None, self.fragment.storage_stats())?
            .infer_error()
    }

    #[pyo3(signature=(columns=None, with_row_address=None))]
    fn open_session(
        self_: PyRef<'_, Self>,
        columns: Option<Vec<String>>,
        with_row_address: Option<bool>,
    ) -> PyResult<FragmentSession> {
        let dataset_schema = self_.fragment.dataset().schema();
        let projection = if let Some(columns) = columns {
            dataset_schema
                .project(&columns)
                .map_err(|e| PyIOError::new_err(e.to_string()))?
        } else {
            dataset_schema.clone()
        };

        let fragment = self_.fragment.clone();
        let session = rt()
            .spawn(Some(self_.py()), async move {
                fragment
                    .open_session(&projection, with_row_address.unwrap_or(false))
                    .await
            })?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        Ok(FragmentSession {
            session: Arc::new(session),
        })
    }

    #[pyo3(signature=(row_indices, columns=None))]
    fn take<'py>(
        self_: PyRef<'py, Self>,
        #[pyo3(from_py_with = extract_fragment_indices)] row_indices: FragmentIndices,
        columns: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let indices = match row_indices {
            FragmentIndices::Offsets(offsets) => offsets,
            FragmentIndices::Positions(positions) => positions
                .into_iter()
                .map(|offset| {
                    u32::try_from(offset).map_err(|_| {
                        PyValueError::new_err(format!(
                            "Fragment offset {offset} is out of range (maximum is {})",
                            u32::MAX
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        };

        let dataset_schema = self_.fragment.dataset().schema();
        let projection = if let Some(columns) = columns {
            dataset_schema
                .project_preserve_system_columns(&columns)
                .map_err(|e| PyIOError::new_err(e.to_string()))?
        } else {
            dataset_schema.clone()
        };

        let fragment = self_.fragment.clone();
        let batch = rt()
            .spawn(Some(self_.py()), async move {
                fragment.take(&indices, &projection).await
            })?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        batch.to_pyarrow(self_.py())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(columns=None, columns_with_transform=None, batch_size=None, filter=None, limit=None, offset=None, with_row_id=None, with_row_address=None, batch_readahead=None, blob_handling=None, order_by=None, use_scalar_index=None, ignored_scalar_indices=None, io_buffer_size=None, late_materialization=None, include_deleted_rows=None, batch_size_bytes=None, strict_batch_size=None, substrait_filter=None, scan_stats_callback=None))]
    fn scanner(
        self_: PyRef<'_, Self>,
        columns: Option<Vec<String>>,
        columns_with_transform: Option<Vec<(String, String)>>,
        batch_size: Option<usize>,
        filter: Option<String>,
        limit: Option<i64>,
        offset: Option<i64>,
        with_row_id: Option<bool>,
        with_row_address: Option<bool>,
        batch_readahead: Option<usize>,
        blob_handling: Option<Bound<PyAny>>,
        order_by: Option<Vec<PyLance<ColumnOrdering>>>,
        use_scalar_index: Option<bool>,
        ignored_scalar_indices: Option<Vec<String>>,
        io_buffer_size: Option<u64>,
        late_materialization: Option<Bound<PyAny>>,
        include_deleted_rows: Option<bool>,
        batch_size_bytes: Option<u64>,
        strict_batch_size: Option<bool>,
        substrait_filter: Option<Vec<u8>>,
        scan_stats_callback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Scanner> {
        let mut scanner = self_.fragment.scan();

        match (columns, columns_with_transform) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "Cannot specify both `columns` and `columns_with_transform`",
                ));
            }
            (Some(cols), None) => {
                scanner
                    .project(&cols)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            (None, Some(cols_with_transform)) => {
                scanner
                    .project_with_transform(&cols_with_transform)
                    .map_err(|err| PyValueError::new_err(err.to_string()))?;
            }
            (None, None) => {}
        }

        if let Some(batch_size) = batch_size {
            scanner.batch_size(batch_size);
        }
        if let Some(f) = filter {
            if substrait_filter.is_some() {
                return Err(PyValueError::new_err(
                    "cannot specify both a string filter and a substrait filter",
                ));
            }
            scanner
                .filter(&f)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(f) = substrait_filter {
            scanner.filter_substrait(&f).infer_error()?;
        }

        scanner
            .limit(limit, offset)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;

        if with_row_id.unwrap_or(false) {
            scanner.with_row_id();
        }
        if with_row_address.unwrap_or(false) {
            scanner.with_row_address();
        }
        if let Some(batch_readahead) = batch_readahead {
            scanner.batch_readahead(batch_readahead);
        }
        if let Some(blob_handling) = blob_handling {
            let handling = if let Ok(handling) = blob_handling.extract::<String>() {
                match handling.as_str() {
                    "all_binary" => BlobHandling::AllBinary,
                    "blobs_descriptions" => BlobHandling::BlobsDescriptions,
                    "all_descriptions" => BlobHandling::AllDescriptions,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "Invalid blob_handling: {other}. Expected one of: all_binary, blobs_descriptions, all_descriptions"
                        )));
                    }
                }
            } else {
                return Err(PyTypeError::new_err("blob_handling must be a str"));
            };

            scanner.blob_handling(handling);
        }
        if let Some(orderings) = order_by {
            let col_orderings = Some(orderings.into_iter().map(|co| co.0).collect());
            scanner
                .order_by(col_orderings)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
        }
        if let Some(io_buffer_size) = io_buffer_size {
            scanner.io_buffer_size(io_buffer_size);
        }
        if let Some(use_scalar_index) = use_scalar_index {
            scanner.use_scalar_index(use_scalar_index);
        }
        if let Some(ignored_scalar_indices) = ignored_scalar_indices {
            scanner.with_ignored_scalar_indices(ignored_scalar_indices);
        }
        if let Some(late_materialization) = late_materialization {
            if let Ok(style_as_bool) = late_materialization.extract::<bool>() {
                if style_as_bool {
                    scanner.materialization_style(MaterializationStyle::AllLate);
                } else {
                    scanner.materialization_style(MaterializationStyle::AllEarly);
                }
            } else if let Ok(columns) = late_materialization.extract::<Vec<String>>() {
                scanner.materialization_style(
                    MaterializationStyle::all_early_except(&columns, self_.fragment.schema())
                        .infer_error()?,
                );
            } else {
                return Err(PyValueError::new_err(
                    "late_materialization must be a bool or a list of strings",
                ));
            }
        }
        if let Some(batch_size_bytes) = batch_size_bytes {
            scanner.batch_size_bytes(batch_size_bytes);
        }
        if let Some(true) = include_deleted_rows {
            scanner.include_deleted_rows();
        }
        if let Some(strict_batch_size) = strict_batch_size {
            scanner.strict_batch_size(strict_batch_size);
        }
        if let Some(scan_stats_callback) = scan_stats_callback {
            let callback = Dataset::make_scan_stats_callback(scan_stats_callback.clone())?;
            scanner.scan_stats_callback(callback);
        }
        let scn = Arc::new(scanner);
        Ok(Scanner::new(scn))
    }

    #[pyo3(signature=(reader, batch_size=None))]
    fn add_columns_from_reader(
        &mut self,
        reader: &Bound<PyAny>,
        batch_size: Option<u32>,
    ) -> PyResult<(PyLance<Fragment>, LanceSchema)> {
        let batches = ArrowArrayStreamReader::from_pyarrow_bound(reader)?;
        let transforms = NewColumnTransform::Reader(Box::new(batches));
        let (fragment, schema, _cleanup) =
            self.add_columns_with_cleanup_inner(transforms, None, batch_size)?;
        Ok((fragment, schema))
    }

    #[pyo3(signature=(reader, batch_size=None))]
    fn add_columns_from_reader_with_cleanup(
        &mut self,
        reader: &Bound<PyAny>,
        batch_size: Option<u32>,
    ) -> PyResult<PyFragmentAddColumnsResult> {
        let batches = ArrowArrayStreamReader::from_pyarrow_bound(reader)?;
        let transforms = NewColumnTransform::Reader(Box::new(batches));
        self.add_columns_with_cleanup_inner(transforms, None, batch_size)
    }

    #[pyo3(signature=(transforms, read_columns=None, batch_size=None))]
    fn add_columns(
        &mut self,
        py: Python<'_>,
        transforms: &Bound<'_, PyAny>,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> PyResult<(PyLance<Fragment>, LanceSchema)> {
        let transforms = transforms_from_python(py, transforms)?;
        let (fragment, schema, _cleanup) =
            self.add_columns_with_cleanup_inner(transforms, read_columns, batch_size)?;
        Ok((fragment, schema))
    }

    #[pyo3(signature=(transforms, read_columns=None, batch_size=None))]
    fn add_columns_with_cleanup(
        &mut self,
        py: Python<'_>,
        transforms: &Bound<'_, PyAny>,
        read_columns: Option<Vec<String>>,
        batch_size: Option<u32>,
    ) -> PyResult<PyFragmentAddColumnsResult> {
        let transforms = transforms_from_python(py, transforms)?;
        self.add_columns_with_cleanup_inner(transforms, read_columns, batch_size)
    }

    fn merge(
        &mut self,
        reader: PyArrowType<ArrowArrayStreamReader>,
        left_on: String,
        right_on: String,
    ) -> PyResult<(PyLance<Fragment>, LanceSchema)> {
        let mut fragment = self.fragment.clone();
        let (fragment, schema) = rt()
            .spawn(None, async move {
                fragment.merge_columns(reader.0, &left_on, &right_on).await
            })?
            .infer_error()?;

        Ok((PyLance(fragment), LanceSchema(schema)))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(reader, left_on, right_on, with_offsets=false, strategy="auto", max_hash_rows=None, max_hash_bytes=None, external_memory_pool_bytes=None, max_temp_directory_bytes=None, skip_null=false))]
    fn update_columns(
        &mut self,
        reader: PyArrowType<ArrowArrayStreamReader>,
        left_on: String,
        right_on: String,
        with_offsets: bool,
        strategy: &str,
        max_hash_rows: Option<usize>,
        max_hash_bytes: Option<usize>,
        external_memory_pool_bytes: Option<u64>,
        max_temp_directory_bytes: Option<u64>,
        skip_null: bool,
    ) -> PyResult<UpdateColumnsResult> {
        let strategy = match strategy {
            "auto" => UpdateJoinStrategy::Auto,
            "hash" => UpdateJoinStrategy::Hash,
            "sort_merge" => UpdateJoinStrategy::SortMerge,
            value => {
                return Err(PyValueError::new_err(format!(
                    "strategy must be one of 'auto', 'hash', or 'sort_merge', got '{value}'"
                )));
            }
        };
        let mut options = UpdateJoinOptions::default()
            .with_strategy(strategy)
            .with_skip_null(skip_null);
        match (max_hash_rows, max_hash_bytes) {
            (Some(max_rows), Some(max_bytes)) => {
                options = options.with_hash_thresholds(max_rows, max_bytes);
            }
            (None, None) => {}
            _ => {
                return Err(PyValueError::new_err(
                    "max_hash_rows and max_hash_bytes must be specified together",
                ));
            }
        }
        if let Some(bytes) = external_memory_pool_bytes {
            options = options.with_external_memory_pool_bytes(bytes);
        }
        if let Some(bytes) = max_temp_directory_bytes {
            options = options.with_max_temp_directory_bytes(bytes);
        }

        let mut fragment = self.fragment.clone();
        let result = rt()
            .spawn(None, async move {
                fragment
                    .update_columns_with_options(reader.0, &left_on, &right_on, options)
                    .await
            })?
            .infer_error()?;
        update_columns_result(result, with_offsets)
    }

    #[pyo3(signature=(reader, batch_size=None, with_offsets=false))]
    fn update_columns_from_stream(
        &self,
        reader: PyArrowType<ArrowArrayStreamReader>,
        batch_size: Option<u32>,
        with_offsets: bool,
    ) -> PyResult<UpdateColumnsResult> {
        let fragment = self.fragment.clone();
        let result = rt()
            .spawn(None, async move {
                fragment
                    .update_columns_from_stream(reader.0, batch_size)
                    .await
            })?
            .infer_error()?;
        update_columns_result(result, with_offsets)
    }

    /// Stage a data overlay supplying new values for cells of this fragment.
    ///
    /// `columns` names the dataset columns the overlay may cover; they are
    /// resolved against the dataset schema so the writer knows their field ids
    /// and exact types. Every batch fed to the writer must carry `_rowaddr`
    /// plus a subset of these columns.
    fn write_overlay(&self, py: Python<'_>, columns: Vec<String>) -> PyResult<OverlayWriter> {
        if columns.is_empty() {
            return Err(PyValueError::new_err(
                "write_overlay requires at least one column to overlay",
            ));
        }
        // `Schema::project` drops system columns instead of failing on them.
        if let Some(column) = columns.iter().find(|c| is_system_column(c)) {
            return Err(PyValueError::new_err(format!(
                "cannot overlay system column '{column}'"
            )));
        }
        let schema = self
            .fragment
            .dataset()
            .schema()
            .project(&columns)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let fragment = self.fragment.clone();
        let writer = rt()
            .spawn(Some(py), async move {
                fragment.write_overlay(&schema).await.map_err(Error::from)
            })?
            .infer_error()?;
        Ok(OverlayWriter::new(writer))
    }

    fn delete(&self, predicate: &str) -> PyResult<Option<Self>> {
        let old_fragment = self.fragment.clone();
        let updated_fragment = rt()
            .block_on(None, async { old_fragment.delete(predicate).await })?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;

        match updated_fragment {
            Some(frag) => Ok(Some(Self::new(frag))),
            None => Ok(None),
        }
    }

    /// Delete rows by their local (within-fragment) physical row offsets.
    ///
    /// Adds the given 0-based offsets to this fragment's deletion vector and
    /// writes a new deletion file. Returns the updated fragment, or None if every
    /// row is now deleted. Unlike `delete(predicate)`, this deletes exactly the
    /// supplied rows without re-evaluating a filter -- useful when the caller
    /// already knows which rows to delete (e.g. offsets collected from a prior
    /// scan), avoiding a redundant predicate evaluation.
    fn delete_rows(&self, offsets: Vec<u32>) -> PyResult<Option<Self>> {
        let old_fragment = self.fragment.clone();
        // The core deletion path also rejects out-of-range offsets; checking
        // here gives a message that names the offending offset.
        let updated_fragment = rt()
            .block_on(None, async {
                let physical_rows = old_fragment.physical_rows().await?;
                if let Some(&offset) = offsets.iter().find(|&&o| o as usize >= physical_rows) {
                    return Err(Error::invalid_input(format!(
                        "delete_rows offset {offset} is out of range for fragment {} \
                         with {physical_rows} rows",
                        old_fragment.id()
                    )));
                }
                old_fragment.extend_deletions(offsets).await
            })?
            .infer_error()?;

        match updated_fragment {
            Some(frag) => Ok(Some(Self::new(frag))),
            None => Ok(None),
        }
    }

    fn schema<'py>(self_: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let schema = self_.fragment.dataset().schema();
        let logical_schema = logical_schema_from_lance(schema);
        logical_schema.to_pyarrow(self_.py())
    }

    /// Returns the data file objects associated with this fragment.
    fn data_files(self_: PyRef<'_, Self>) -> PyResult<Vec<PyLance<DataFile>>> {
        let data_files: Vec<_> = self_
            .fragment
            .metadata()
            .files
            .iter()
            .map(|f| PyLance(f.clone()))
            .collect();
        Ok(data_files)
    }

    fn deletion_file(&self) -> PyResult<Option<String>> {
        let deletion = self.fragment.metadata().deletion_file.clone();
        Ok(deletion
            .filter(|d| !d.is_inline())
            .map(|d| deletion_file_path(&Default::default(), self.id() as u64, &d).to_string()))
    }

    /// Deleted physical row offsets in this fragment, or `None` if it has no
    /// deletion file.
    ///
    /// Offsets are fragment-local, matching Rust `DeletionVector`. Inline
    /// deletion vectors stored in fragment metadata are included.
    fn deletion_vector(&self) -> PyResult<Option<crate::bitmap::PyBitmap>> {
        // Release the GIL before waiting. A Python namespace refreshes expired
        // credentials on a worker via `Python::attach`; holding the GIL here
        // deadlocks that refresh and the call never returns.
        let deletion_vector = rt()
            .block_on(None, self.fragment.get_deletion_vector())?
            .infer_error()?;
        Ok(deletion_vector
            .map(|vector| crate::bitmap::PyBitmap::new(RoaringBitmap::from(vector.as_ref()))))
    }

    #[getter]
    fn num_deletions(&self) -> PyResult<usize> {
        rt().block_on(None, self.fragment.count_deletions())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    #[getter]
    fn physical_rows(&self) -> PyResult<usize> {
        rt().block_on(None, self.fragment.physical_rows())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }

    fn validate(&self) -> PyResult<()> {
        rt().block_on(None, self.fragment.validate())?
            .map_err(|err| PyIOError::new_err(err.to_string()))
    }
}

impl From<FileFragment> for LanceFragment {
    fn from(fragment: FileFragment) -> Self {
        fragment.fragment
    }
}

/// Stages one data overlay file for one fragment.
///
/// Wraps [`lance::dataset::OverlayWriter`]. `finish` and `abort` consume the
/// Rust writer, so it lives in an `Option` that is emptied by whichever of the
/// two runs first; later calls report the writer as closed. Dropping an
/// unfinished writer discards the staged file, mirroring `LanceFileWriter`.
#[pyclass(name = "_OverlayWriter", module = "_lib")]
pub struct OverlayWriter {
    inner: Arc<Mutex<Option<LanceOverlayWriter>>>,
}

impl OverlayWriter {
    fn new(writer: LanceOverlayWriter) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Some(writer))),
        }
    }

    async fn discard(inner: &Mutex<Option<LanceOverlayWriter>>) {
        if let Some(writer) = inner.lock().await.take() {
            writer.abort().await;
        }
    }

    fn closed_error() -> PyErr {
        PyRuntimeError::new_err("overlay writer has already been finished or aborted")
    }
}

#[pymethods]
impl OverlayWriter {
    /// Stage the values in `batch`.
    ///
    /// The batch must contain a non-null `UInt64` `_rowaddr` column addressing
    /// rows of the opened fragment in strictly ascending order, plus one or more
    /// of the declared overlay columns. Row addresses must also ascend across
    /// successive batches for each column.
    fn write_batch(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<()> {
        let inner = self.inner.clone();
        rt().spawn(Some(py), async move {
            let mut guard = inner.lock().await;
            let writer = guard.as_mut().ok_or_else(Self::closed_error)?;
            writer
                .write_batch(&batch.0)
                .await
                .map_err(Error::from)
                .infer_error()
        })?
    }

    /// Close the staged file and describe it as a `DataOverlayGroup`.
    ///
    /// Returns `None` when no cells were staged; the empty file is removed.
    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.inner.clone();
        let group: Option<DataOverlayGroup> = rt().spawn(Some(py), async move {
            let writer = inner.lock().await.take().ok_or_else(Self::closed_error)?;
            writer.finish().await.map_err(Error::from).infer_error()
        })??;
        match group {
            Some(group) => Ok(PyLance(&group).into_pyobject(py)?.unbind()),
            None => Ok(py.None()),
        }
    }

    /// Discard the staged file. A no-op once the writer is finished or aborted.
    fn abort(&self, py: Python<'_>) -> PyResult<()> {
        let inner = self.inner.clone();
        rt().spawn(Some(py), async move { Self::discard(&inner).await })
    }
}

impl Drop for OverlayWriter {
    fn drop(&mut self) {
        if self.inner.try_lock().is_ok_and(|writer| writer.is_none()) {
            return;
        }

        // An interrupted write or a storage callback may need the GIL. Cleanup
        // must still run synchronously even when the caller's token is cancelled.
        let cleanup = || {
            let abort = || rt().runtime.block_on(Self::discard(&self.inner));
            // A current-thread runtime cannot hand off its worker to block in place.
            if Handle::try_current()
                .is_ok_and(|h| h.runtime_flavor() == RuntimeFlavor::CurrentThread)
            {
                std::thread::scope(|scope| {
                    scope.spawn(abort);
                });
            } else {
                tokio::task::block_in_place(abort);
            }
        };
        if Python::try_attach(|py| py.detach(cleanup)).is_none() {
            cleanup();
        }
    }
}

fn do_write_fragments(
    dest: PyWriteDest,
    reader: &Bound<PyAny>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Transaction> {
    let batches = convert_reader(reader)?;

    let params = match kwargs {
        Some(params) => get_write_params(params, &dest.table_root_uri()?)?.unwrap_or_default(),
        None => WriteParams::default(),
    };

    rt().block_on(
        Some(reader.py()),
        InsertBuilder::new(dest.as_dest())
            .with_params(&params)
            .execute_uncommitted_stream(batches),
    )?
    .map_err(|err| PyIOError::new_err(err.to_string()))
}

#[pyfunction(name = "_write_fragments")]
#[pyo3(signature = (dest, reader, **kwargs))]
pub fn write_fragments(
    dest: PyWriteDest,
    reader: &Bound<'_, PyAny>,
    kwargs: Option<&Bound<PyDict>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let written = do_write_fragments(dest, reader, kwargs)?;

    let get_fragments = |operation| match operation {
        Operation::Overwrite { fragments, .. } => Ok(fragments),
        Operation::Append { fragments, .. } => Ok(fragments),
        _ => Err(Error::internal("Unexpected operation")),
    };
    let fragments =
        get_fragments(written.operation).map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

    export_vec(reader.py(), &fragments)
}

#[pyfunction(name = "_write_fragments_transaction")]
#[pyo3(signature = (dest, reader, **kwargs))]
pub fn write_fragments_transaction<'py>(
    dest: PyWriteDest,
    reader: &'py Bound<'py, PyAny>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let written = do_write_fragments(dest, reader, kwargs)?;

    PyLance(written).into_pyobject(reader.py())
}

fn convert_reader(reader: &Bound<PyAny>) -> PyResult<Box<dyn RecordBatchReader + Send + 'static>> {
    if reader.is_instance_of::<Scanner>() {
        let scanner: Scanner = reader.extract()?;
        let reader = rt().block_on(
            Some(reader.py()),
            scanner
                .to_reader()
                .map_err(|err| PyValueError::new_err(err.to_string())),
        )??;
        Ok(Box::new(reader))
    } else {
        Ok(Box::new(ArrowArrayStreamReader::from_pyarrow_bound(
            reader,
        )?))
    }
}

#[pyclass(name = "DeletionFile", module = "lance.fragment")]
pub struct PyDeletionFile(pub DeletionFile);

#[pymethods]
impl PyDeletionFile {
    #[new]
    #[pyo3(signature = (read_version, id, file_type, num_deleted_rows, base_id=None, inline=None, path=None))]
    fn new(
        read_version: u64,
        id: u64,
        file_type: &str,
        num_deleted_rows: usize,
        base_id: Option<u32>,
        inline: Option<Vec<u8>>,
        path: Option<String>,
    ) -> PyResult<Self> {
        let inline = inline.map(bytes::Bytes::from);
        let file_type = match file_type {
            "array" => DeletionFileType::Array,
            "bitmap" => DeletionFileType::Bitmap,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "file_type must be either 'array' or 'bitmap', got '{}'",
                    file_type
                )));
            }
        };
        let deletion_file = DeletionFile {
            read_version,
            id,
            file_type,
            num_deleted_rows: Some(num_deleted_rows),
            base_id,
            path,
            inline,
        };
        deletion_file
            .validate_location()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self(deletion_file))
    }

    fn asdict(slf: PyRef<'_, Self>) -> PyResult<Bound<'_, PyDict>> {
        let dict = PyDict::new(slf.py());

        dict.set_item(intern!(slf.py(), "read_version"), slf.0.read_version)?;
        dict.set_item(intern!(slf.py(), "id"), slf.0.id)?;
        dict.set_item(intern!(slf.py(), "file_type"), slf.file_type())?;
        dict.set_item(
            intern!(slf.py(), "num_deleted_rows"),
            slf.0.num_deleted_rows,
        )?;
        dict.set_item(intern!(slf.py(), "base_id"), slf.0.base_id)?;
        dict.set_item(intern!(slf.py(), "path"), &slf.0.path)?;
        // A list of ints rather than bytes, so the dict stays JSON-serializable.
        let inline = match &slf.0.inline {
            Some(bytes) => PyList::new(slf.py(), bytes.iter().copied())?
                .into_any()
                .unbind(),
            None => slf.py().None(),
        };
        dict.set_item(intern!(slf.py(), "inline"), inline)?;

        Ok(dict)
    }

    fn __repr__(&self) -> String {
        let mut repr = "DeletionFile(".to_string();
        write!(repr, "type='{}'", self.file_type()).unwrap();
        if let Some(num_deleted_rows) = self.0.num_deleted_rows {
            write!(repr, ", num_deleted_rows={}", num_deleted_rows).unwrap();
        }
        write!(repr, ")").unwrap();
        repr
    }

    #[getter]
    fn read_version(&self) -> u64 {
        self.0.read_version
    }

    #[getter]
    fn id(&self) -> u64 {
        self.0.id
    }

    #[getter]
    fn num_deleted_rows(&self) -> Option<usize> {
        self.0.num_deleted_rows
    }

    #[getter]
    fn file_type(&self) -> &str {
        match self.0.file_type {
            DeletionFileType::Array => "array",
            DeletionFileType::Bitmap => "bitmap",
        }
    }

    #[getter]
    fn base_id(&self) -> &Option<u32> {
        &self.0.base_id
    }

    /// The stored relative deletion file path when explicitly set, else None.
    #[getter]
    fn stored_path(&self) -> Option<&str> {
        self.0.path.as_deref()
    }

    /// The serialized deletion bitmap when it is stored in the manifest, else None.
    #[getter]
    fn inline(&self) -> Option<Vec<u8>> {
        self.0.inline.as_ref().map(|bytes| bytes.to_vec())
    }

    /// The path of the deletion file, or None when the vector is stored inline
    /// and no file exists.
    #[pyo3(signature = (fragment_id, base_uri=None))]
    fn path(&self, fragment_id: u64, base_uri: Option<&str>) -> PyResult<Option<String>> {
        if self.0.is_inline() {
            return Ok(None);
        }
        let base_path = if let Some(base_uri) = base_uri {
            Path::from_url_path(base_uri).map_err(|e| {
                PyValueError::new_err(format!("Invalid base URI: {}: {}", base_uri, e))
            })?
        } else {
            Path::default()
        };
        Ok(Some(
            deletion_file_path(&base_path, fragment_id, &self.0).to_string(),
        ))
    }

    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not dump CompactionPlan due to error: {}",
                err
            ))
        })
    }

    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let deletion_file = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!("Could not load DeletionFile due to error: {}", err))
        })?;
        Ok(Self(deletion_file))
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.fragment")?
            .getattr("DeletionFile")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for CompactionTask",
            )),
        }
    }
}

#[pyclass(name = "RowIdMeta", module = "lance.fragment")]
pub struct PyRowIdMeta(pub RowIdMeta);

#[pyclass(name = "RowDatasetVersionMeta", module = "lance.fragment")]
pub struct PyRowDatasetVersionMeta(pub RowDatasetVersionMeta);

#[pymethods]
impl PyRowIdMeta {
    fn asdict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        pythonize::pythonize(py, &self.0)
            .map(|b| b.unbind())
            .map_err(|err| PyValueError::new_err(format!("Could not convert RowIdMeta: {}", err)))
    }

    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not dump CompactionPlan due to error: {}",
                err
            ))
        })
    }

    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let row_id_meta = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!("Could not load RowIdMeta due to error: {}", err))
        })?;
        Ok(Self(row_id_meta))
    }

    #[staticmethod]
    pub fn from_dict(dict: &Bound<'_, PyAny>) -> PyResult<Self> {
        let row_id_meta: RowIdMeta = pythonize::depythonize(dict)
            .map_err(|err| PyValueError::new_err(format!("Could not load RowIdMeta: {}", err)))?;
        Ok(Self(row_id_meta))
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.fragment")?
            .getattr("RowIdMeta")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for CompactionTask",
            )),
        }
    }
}

#[pymethods]
impl PyRowDatasetVersionMeta {
    fn asdict(&self) -> PyResult<Bound<'_, PyDict>> {
        Err(PyNotImplementedError::new_err(
            "PyRowDatasetVersionMeta.asdict is not yet supported.",
        ))
    }

    pub fn json(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not serialize RowDatasetVersionMeta due to error: {}",
                err
            ))
        })
    }

    #[staticmethod]
    pub fn from_json(json: String) -> PyResult<Self> {
        let dataset_version_meta = serde_json::from_str(&json).map_err(|err| {
            PyValueError::new_err(format!(
                "Could not load RowDatasetVersionMeta due to error: {}",
                err
            ))
        })?;
        Ok(Self(dataset_version_meta))
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let state = self.json()?;
        let state = PyTuple::new(py, vec![state])?.extract()?;
        let from_json = PyModule::import(py, "lance.fragment")?
            .getattr("RowDatasetVersionMeta")?
            .getattr("from_json")?
            .extract()?;
        Ok((from_json, state))
    }

    pub fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => Ok(self.0 == other.0),
            CompareOp::Ne => Ok(self.0 != other.0),
            _ => Err(PyNotImplementedError::new_err(
                "Only == and != are supported for RowDatasetVersionMeta",
            )),
        }
    }
}

#[pyclass(
    name = "FragmentSession",
    module = "_lib",
    subclass,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct FragmentSession {
    session: Arc<lance::dataset::fragment::session::FragmentSession>,
}

#[pymethods]
impl FragmentSession {
    #[pyo3(signature=(indices))]
    pub fn take<'py>(
        self_: PyRef<'py, Self>,
        #[pyo3(from_py_with = extract_session_offsets)] indices: Vec<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let session = self_.session.clone();
        let batch = rt()
            .spawn(
                Some(self_.py()),
                async move { session.take(&indices).await },
            )?
            .map_err(|err| PyIOError::new_err(err.to_string()))?;
        batch.to_pyarrow(self_.py())
    }
}

impl FromPyObject<'_, '_> for PyLance<Fragment> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let files = extract_vec(&ob.getattr("files")?)?;

        let deletion_file: Option<PyRef<PyDeletionFile>> =
            ob.getattr("deletion_file")?.extract()?;
        let deletion_file = deletion_file.map(|f| f.0.clone());

        let row_id_meta: Option<PyRef<PyRowIdMeta>> = ob.getattr("row_id_meta")?.extract()?;
        let row_id_meta = row_id_meta.map(|r| r.0.clone());
        let last_updated_at_version_meta: Option<PyRef<PyRowDatasetVersionMeta>> =
            ob.getattr("last_updated_at_version_meta")?.extract()?;
        let last_updated_at_version_meta = last_updated_at_version_meta.map(|r| r.0.clone());
        let created_at_version_meta: Option<PyRef<PyRowDatasetVersionMeta>> =
            ob.getattr("created_at_version_meta")?.extract()?;
        let created_at_version_meta = created_at_version_meta.map(|r| r.0.clone());

        Ok(Self(Fragment {
            id: ob.getattr("id")?.extract()?,
            files,
            deletion_file,
            physical_rows: ob.getattr("physical_rows")?.extract()?,
            row_id_meta,
            last_updated_at_version_meta,
            created_at_version_meta,
            // Round-tripped so overlays survive operations that pass existing
            // fragments back (a manual Delete/Update/Merge commit). Sorting
            // newest-last is deferred to the manifest reload after commit.
            overlays: extract_vec::<DataOverlayFile>(&ob.getattr("overlays")?)?,
            // Tolerate objects predating these attributes; absent means no
            // clustering reference and no generic metadata.
            clustering_id: match ob.getattr("clustering_id") {
                Ok(value) => value.extract::<Option<u32>>()?,
                Err(_) => None,
            },
            metadata: match ob.getattr("metadata") {
                Ok(value) => value.extract()?,
                Err(_) => Default::default(),
            },
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&Fragment> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let cls = py
            .import(intern!(py, "lance.fragment"))
            .and_then(|m| m.getattr("FragmentMetadata"))
            .expect("FragmentMetadata class not found");

        let files = export_vec(py, &self.0.files)?;
        let deletion_file = self
            .0
            .deletion_file
            .as_ref()
            .map(|f| PyDeletionFile(f.clone()));
        let row_id_meta = self.0.row_id_meta.as_ref().map(|r| PyRowIdMeta(r.clone()));
        let last_updated_at_version_meta = self
            .0
            .last_updated_at_version_meta
            .as_ref()
            .map(|r| PyRowDatasetVersionMeta(r.clone()));
        let created_at_version_meta = self
            .0
            .created_at_version_meta
            .as_ref()
            .map(|r| PyRowDatasetVersionMeta(r.clone()));
        let overlays = export_vec(py, &self.0.overlays)?;

        cls.call1((
            self.0.id,
            files,
            self.0.physical_rows,
            deletion_file,
            row_id_meta,
            created_at_version_meta,
            last_updated_at_version_meta,
            overlays,
            self.0.clustering_id,
            self.0.metadata.clone(),
        ))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<Fragment> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyLance(&self.0).into_pyobject(py)
    }
}

impl FromPyObject<'_, '_> for PyLance<DataFile> {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let file_size_bytes: Option<u64> = ob.getattr("file_size_bytes")?.extract()?;
        let file_size_bytes = CachedFileSize::new(file_size_bytes.unwrap_or(0));
        let file_metadata_size_bytes: Option<u64> =
            ob.getattr("file_metadata_size_bytes")?.extract()?;
        let fields: Vec<i32> = ob.getattr("fields")?.extract()?;
        let column_indices: Vec<i32> = ob.getattr("column_indices")?.extract()?;
        Ok(Self(DataFile {
            path: ob.getattr("path")?.extract()?,
            fields: fields.into(),
            column_indices: column_indices.into(),
            file_major_version: ob.getattr("file_major_version")?.extract()?,
            file_minor_version: ob.getattr("file_minor_version")?.extract()?,
            file_size_bytes,
            file_metadata_size_bytes: file_metadata_size_bytes.and_then(NonZero::new),
            base_id: ob.getattr("base_id")?.extract()?,
        }))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&DataFile> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let cls = py
            .import(intern!(py, "lance.fragment"))
            .and_then(|m| m.getattr("DataFile"))
            .expect("DataFile class not found");

        let file_size_bytes = self.0.file_size_bytes.get().map(u64::from);
        cls.call1((
            &self.0.path,
            self.0.fields.to_vec(),
            self.0.column_indices.to_vec(),
            self.0.file_major_version,
            self.0.file_minor_version,
            file_size_bytes,
            self.0.base_id,
            self.0.file_metadata_size_bytes.map(NonZero::get),
        ))
    }
}

impl<'py> IntoPyObject<'py> for PyLance<DataFile> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PyLance(&self.0).into_pyobject(py)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    async fn drop_with_pending_callback() {
        let pending = Python::attach(|_| {
            let writer = OverlayWriter {
                inner: Arc::new(Mutex::new(None)),
            };
            // Model an in-flight operation that needs Python before releasing the writer.
            let inner = writer.inner.clone();
            let guard = inner.clone().try_lock_owned().unwrap();
            let pending = rt().runtime.spawn(async move {
                let callback = tokio::task::spawn_blocking(|| Python::attach(|_| ()));
                let result = tokio::time::timeout(Duration::from_secs(5), callback).await;
                drop(guard);
                result.expect("drop held the GIL").unwrap();
            });
            drop(writer);
            assert!(inner.try_lock().is_ok());
            pending
        });
        pending.await.unwrap();
    }

    #[tokio::test]
    async fn test_overlay_writer_drop_on_runtime() {
        Python::initialize();
        // Exercise both the current-thread test runtime and a Lance worker.
        drop_with_pending_callback().await;
        rt().runtime
            .spawn(drop_with_pending_callback())
            .await
            .unwrap();
    }
}
