// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod partition_artifact;
pub(crate) mod scalar;

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, UInt64Type};
use arrow::pyarrow::{PyArrowType, ToPyArrow};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, cast::AsArray, make_array};
use arrow_data::ArrayData;
use chrono::{DateTime, Utc};
use futures::TryStreamExt;
use lance::dataset::Dataset as LanceDataset;
use lance::dataset::rowids::load_row_id_sequence;
use lance::index::vector::ivf::builder::write_vector_storage;
use lance::index::vector::pq::build_pq_model_in_fragments;
use lance::index::{
    DatasetIndexExt, IndexLabelStatistics, IndexNGramStatistics, IndexScanCoverage,
    IndexScanEntryCount, IndexScanEntryUnit, IndexScanFtsStatistics, IndexScanHnswStatistics,
    IndexScanIvfStatistics, IndexScanScalarStatistics, IndexScanSegmentStatistics,
    IndexScanStatistics, IndexSegment, IndexTermStatistics, IntoIndexSegment,
};
use lance::io::Storage;
use lance_arrow::list::ListArrayExt;
use lance_core::ROW_ID;
use lance_core::datatypes::Schema;
use lance_index::progress::NoopIndexBuildProgress;
use lance_index::resources::admission::check_unscoped_index_build;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::vector::ivf::shuffler::{IvfShuffler, shuffle_vectors};
use lance_index::vector::utils::is_finite;
use lance_index::vector::{
    ivf::{IvfBuildParams, storage::IvfModel},
    pq::{PQBuildParams, ProductQuantizer},
    quantizer::QuantizerBuildParams,
};
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_fsl;
use lance_table::format::{IndexMetadata, list_index_files_with_sizes};
use pyo3::Bound;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModuleMethods;
use pyo3::{
    PyResult, Python, pyfunction,
    types::{PyList, PyModule},
    wrap_pyfunction,
};
use roaring::{RoaringBitmap, RoaringTreemap};

use lance::index::DatasetIndexInternalExt;

use crate::bitmap::PyBitmap;
use crate::dataset::scalar_value_to_py;
use crate::fragment::FileFragment;
use crate::utils::{PyJson, PyLance, parse_distance_type};
use crate::{
    dataset::Dataset, error::PythonErrorExt, file::storage_from_uri_or_path_no_options, rt,
};
use lance::index::vector::ivf::write_ivf_pq_file_from_existing_index;
use lance_index::{IndexDescription, IndexType};
use uuid::Uuid;

#[pyclass(
    name = "IndexConfig",
    module = "lance.indices",
    get_all,
    from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyIndexConfig {
    pub index_type: String,
    pub config: String,
}

#[pymethods]
impl PyIndexConfig {
    #[new]
    fn new(index_type: &str, config: &str) -> PyResult<Self> {
        Ok(Self {
            index_type: index_type.to_string(),
            config: config.to_string(),
        })
    }
}

#[pyclass(name = "IndexSegment", module = "lance.indices", skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyIndexSegment {
    pub(crate) inner: IndexSegment,
}

#[pymethods]
impl PyIndexSegment {
    #[getter]
    fn uuid(&self) -> String {
        self.inner.uuid().to_string()
    }

    #[getter]
    fn fragment_ids(&self) -> crate::bitmap::PyBitmap {
        crate::bitmap::PyBitmap::new(self.inner.fragment_bitmap().clone())
    }

    #[getter]
    fn index_version(&self) -> i32 {
        self.inner.index_version()
    }

    fn __repr__(&self) -> String {
        format!(
            "IndexSegment(uuid={}, fragment_ids={}, index_version={})",
            self.uuid(),
            self.fragment_ids().__repr__(),
            self.index_version()
        )
    }
}

pub(crate) fn index_metadata_to_segment(metadata: IndexMetadata) -> PyResult<IndexSegment> {
    metadata.into_index_segment().infer_error()
}

pub(crate) fn extract_index_segments(segments: &Bound<'_, PyAny>) -> PyResult<Vec<IndexSegment>> {
    let mut extracted = Vec::new();
    for item in segments.try_iter()? {
        let item = item?;
        match item.extract::<PyRef<'_, PyIndexSegment>>() {
            Ok(segment) => extracted.push(segment.inner.clone()),
            Err(segment_err) => match item.extract::<PyLance<IndexMetadata>>() {
                Ok(metadata) => extracted.push(index_metadata_to_segment(metadata.0)?),
                Err(metadata_err) => {
                    return Err(PyTypeError::new_err(format!(
                        "commit_existing_index_segments expected IndexSegment or Index items; \
                         failed to read item as IndexSegment ({segment_err}) or Index ({metadata_err})"
                    )));
                }
            },
        }
    }
    Ok(extracted)
}

pub(crate) fn parse_index_segment_ids(
    index_segments: Option<Vec<String>>,
) -> PyResult<Option<Vec<Uuid>>> {
    index_segments
        .map(|segments| {
            segments
                .into_iter()
                .map(|segment| {
                    Uuid::parse_str(&segment).map_err(|err| {
                        PyValueError::new_err(format!(
                            "invalid index segment uuid '{segment}': {err}"
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()
}

#[pyclass(name = "IvfModel", module = "lance.indices", skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyIvfModel {
    pub(crate) inner: IvfModel,
}

#[pymethods]
impl PyIvfModel {
    #[getter]
    fn centroids<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        if let Some(centroids) = &self.inner.centroids {
            let data = centroids.clone().into_data();
            Ok(Some(data.to_pyarrow(py)?))
        } else {
            Ok(None)
        }
    }
}

/// Internal helper to fetch an IVF model for the given index name.
async fn do_get_ivf_model(dataset: &Dataset, index_name: &str) -> PyResult<IvfModel> {
    use lance_index::metrics::NoOpMetricsCollector;

    // Load index metadata list
    let idx_metas = dataset.ds.load_indices().await.infer_error()?; // Convert Lance error to PyErr

    // Find the index by name
    let idx_meta = idx_metas
        .iter()
        .find(|idx| idx.name == index_name)
        .ok_or_else(|| PyValueError::new_err(format!("Index \"{}\" not found", index_name)))?;

    if idx_meta.fields.is_empty() {
        return Err(PyValueError::new_err("Index has no fields"));
    }

    // A nested column is only found by its full path, not its leaf name.
    let column = dataset
        .ds
        .schema()
        .field_path(idx_meta.fields[0])
        .map_err(|_| PyValueError::new_err("Failed to resolve index field"))?;

    // Open the vector index
    let vindex = dataset
        .ds
        .open_vector_index(&column, &idx_meta.uuid, &NoOpMetricsCollector)
        .await
        .infer_error()?;

    // Clone the IVF model
    Ok(vindex.ivf_model().clone())
}

#[pyfunction]
fn get_ivf_model(py: Python<'_>, dataset: &Dataset, index_name: &str) -> PyResult<Py<PyIvfModel>> {
    let ivf_model = rt().block_on(Some(py), do_get_ivf_model(dataset, index_name))??;
    Py::new(py, PyIvfModel { inner: ivf_model })
}

#[allow(clippy::too_many_arguments)]
async fn do_train_ivf_model(
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    num_partitions: u32,
    distance_type: DistanceType,
    sample_rate: u32,
    max_iters: u32,
    fragment_ids: Option<Vec<u32>>,
) -> PyResult<ArrayData> {
    let params = IvfBuildParams {
        max_iters: max_iters as usize,
        sample_rate: sample_rate as usize,
        num_partitions: Some(num_partitions as usize),
        ..Default::default()
    };
    let ivf_model = lance::index::vector::ivf::build_ivf_model(
        dataset.ds.as_ref(),
        column,
        dimension,
        distance_type,
        &params,
        fragment_ids.as_deref(),
        Arc::new(NoopIndexBuildProgress),
    )
    .await
    .infer_error()?;
    let centroids = ivf_model.centroids.unwrap();
    Ok(centroids.into_data())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(dataset, column, dimension, num_partitions, distance_type, sample_rate, max_iters, fragment_ids=None))]
fn train_ivf_model<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    num_partitions: u32,
    distance_type: &str,
    sample_rate: u32,
    max_iters: u32,
    fragment_ids: Option<Vec<u32>>,
) -> PyResult<Bound<'py, PyAny>> {
    let distance_type = parse_distance_type(distance_type)?;
    let centroids = rt().block_on(
        Some(py),
        do_train_ivf_model(
            dataset,
            column,
            dimension,
            num_partitions,
            distance_type,
            sample_rate,
            max_iters,
            fragment_ids,
        ),
    )??;
    centroids.to_pyarrow(py)
}

#[allow(clippy::too_many_arguments)]
async fn do_train_pq_model(
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    num_subvectors: u32,
    distance_type: DistanceType,
    sample_rate: u32,
    max_iters: u32,
    num_bits: u32,
    ivf_model: IvfModel,
    fragment_ids: Option<Vec<u32>>,
) -> PyResult<ArrayData> {
    let params = PQBuildParams {
        num_sub_vectors: num_subvectors as usize,
        num_bits: num_bits as usize,
        max_iters: max_iters as usize,
        sample_rate: sample_rate as usize,
        ..Default::default()
    };
    let pq_model = build_pq_model_in_fragments(
        dataset.ds.as_ref(),
        column,
        dimension,
        distance_type,
        &params,
        // Dot builds encode raw vectors, so train on residuals only when the build does.
        PQBuildParams::use_residual(distance_type).then_some(&ivf_model),
        fragment_ids.as_deref(),
    )
    .await
    .infer_error()?;
    Ok(pq_model.codebook.into_data())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(dataset, column, dimension, num_subvectors, distance_type, sample_rate, max_iters, ivf_centroids, fragment_ids=None, num_bits=8))]
fn train_pq_model<'py>(
    py: Python<'py>,
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    num_subvectors: u32,
    distance_type: &str,
    sample_rate: u32,
    max_iters: u32,
    ivf_centroids: PyArrowType<ArrayData>,
    fragment_ids: Option<Vec<u32>>,
    num_bits: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let ivf_centroids = ivf_centroids.0;
    let ivf_centroids = FixedSizeListArray::from(ivf_centroids);
    let ivf_model = IvfModel {
        centroids: Some(ivf_centroids),
        offsets: vec![],
        lengths: vec![],
        loss: None,
    };
    let distance_type = parse_distance_type(distance_type)?;
    let codebook = rt().block_on(
        Some(py),
        do_train_pq_model(
            dataset,
            column,
            dimension,
            num_subvectors,
            distance_type,
            sample_rate,
            max_iters,
            num_bits,
            ivf_model,
            fragment_ids,
        ),
    )??;
    codebook.to_pyarrow(py)
}

/// Mint one RaBitQ rotation and return it as a JSON string.
///
/// Distributed IVF_RQ builds must pin a single rotation across all workers so that
/// independently built per-fragment segments rotate vectors identically and their
/// binary codes remain comparable when merged. A driver calls this once and broadcasts
/// the resulting string to every `create_index_uncommitted(..., rabitq_model=...)` call.
///
/// The rotation is always the "fast" rotation since its sign vector is JSON-serializable,
/// whereas the "matrix" rotation stores a dense matrix in a binary buffer that is dropped by
/// the JSON wire format. `dtype` is accepted for API symmetry but does not affect the fast
/// rotation.
///
/// # Example (Python)
///
/// ```python
/// from lance.lance import indices
///
/// # Mint one model and broadcast `model` to every worker.
/// model = indices.build_rq_model(dimension=128, num_bits=5)
/// seg = ds.create_index_uncommitted(
///     column="vector",
///     index_type="IVF_RQ",
///     num_partitions=256,
///     ivf_centroids=centroids,
///     rabitq_model=model,
///     fragment_ids=my_fragments,
/// )
/// ```
#[pyfunction]
#[pyo3(signature = (dimension, num_bits=5, dtype="float32"))]
pub fn build_rq_model(dimension: usize, num_bits: u8, dtype: &str) -> PyResult<String> {
    use arrow::datatypes::{Float16Type, Float32Type, Float64Type};
    use lance_index::vector::bq::RQRotationType;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::quantizer::Quantization;

    if !dimension.is_multiple_of(u8::BITS as usize) {
        return Err(PyValueError::new_err(
            "dimension must be divisible by 8 for IVF_RQ",
        ));
    }
    let dim = dimension as i32;
    let rotation = RQRotationType::Fast;
    let quantizer = match dtype.to_lowercase().as_str() {
        "float16" => RabitQuantizer::new_with_rotation::<Float16Type>(num_bits, dim, rotation),
        "float32" => RabitQuantizer::new_with_rotation::<Float32Type>(num_bits, dim, rotation),
        "float64" => RabitQuantizer::new_with_rotation::<Float64Type>(num_bits, dim, rotation),
        other => {
            return Err(PyValueError::new_err(format!("unsupported dtype: {other}")));
        }
    };
    serde_json::to_string(&quantizer.metadata(None))
        .map_err(|e| PyValueError::new_err(format!("failed to serialize RQ model: {e}")))
}

#[allow(clippy::too_many_arguments)]
async fn do_transform_vectors(
    dataset: &Dataset,
    column: &str,
    distance_type: DistanceType,
    ivf_centroids: FixedSizeListArray,
    pq_model: ProductQuantizer,
    dst_uri: &str,
    fragments: Vec<FileFragment>,
    partitions_ds_uri: Option<&str>,
) -> PyResult<()> {
    let num_rows = dataset.ds.count_rows(None).await.infer_error()?;
    let fragments = fragments.iter().map(|item| item.metadata().0).collect();
    let transform_input = dataset
        .ds
        .scan()
        .with_fragments(fragments)
        .project(&[column])
        .infer_error()?
        .with_row_id()
        .batch_size(8192)
        .try_into_stream()
        .await
        .infer_error()?;

    let (obj_store, path) = storage_from_uri_or_path_no_options(dst_uri).await?;
    let writer = obj_store
        .create(&path)
        .await
        .map_err(lance_core::Error::from)
        .infer_error()?;
    write_vector_storage(
        &dataset.ds,
        transform_input,
        num_rows as u64,
        ivf_centroids,
        pq_model,
        distance_type,
        column,
        writer,
        partitions_ds_uri,
    )
    .await
    .infer_error()?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(dataset, column, dimension, num_subvectors, distance_type, ivf_centroids, pq_codebook, dst_uri, fragments, partitions_ds_uri=None, num_bits=8))]
pub fn transform_vectors(
    py: Python<'_>,
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    num_subvectors: u32,
    distance_type: &str,
    ivf_centroids: PyArrowType<ArrayData>,
    pq_codebook: PyArrowType<ArrayData>,
    dst_uri: &str,
    fragments: Vec<FileFragment>,
    partitions_ds_uri: Option<&str>,
    num_bits: u32,
) -> PyResult<()> {
    let ivf_centroids = ivf_centroids.0;
    let ivf_centroids = FixedSizeListArray::from(ivf_centroids);
    let codebook = pq_codebook.0;
    let codebook = FixedSizeListArray::from(codebook);
    lance_index::vector::pq::validate_supplied_codebook(
        codebook.values().len(),
        dimension,
        num_subvectors as usize,
        num_bits as usize,
    )
    .infer_error()?;
    let (_, value_type) =
        lance::index::vector::utils::get_vector_type(dataset.ds.schema(), column).infer_error()?;
    lance_index::vector::pq::validate_codebook_value_type(&codebook.value_type(), &value_type)
        .infer_error()?;
    let distance_type = parse_distance_type(distance_type)?;
    // Codes go to the nearest codeword by L2 for every metric, as every other
    // PQ build does (the IVF transform has already normalized the vectors for
    // Cosine). The metric itself is what `load_shuffled_vectors` writes into
    // the index and what search uses.
    let pq = ProductQuantizer::new(
        num_subvectors as usize,
        num_bits,
        dimension,
        codebook,
        DistanceType::L2,
    );
    rt().block_on(
        Some(py),
        do_transform_vectors(
            dataset,
            column,
            distance_type,
            ivf_centroids,
            pq,
            dst_uri,
            fragments,
            partitions_ds_uri,
        ),
    )?
}

#[allow(deprecated)]
async fn do_shuffle_transformed_vectors(
    unsorted_filenames: Vec<String>,
    dir_path: &str,
    ivf_centroids: FixedSizeListArray,
    shuffle_output_root_filename: &str,
) -> PyResult<Vec<String>> {
    let (obj_store, path) = Storage::from_path(dir_path)
        .map_err(lance_core::Error::from)
        .infer_error()?;
    if !obj_store.is_local() {
        return Err(PyValueError::new_err(
            "shuffle_vectors input and output path is currently required to be local",
        ));
    }
    let partition_files = shuffle_vectors(
        unsorted_filenames,
        path,
        ivf_centroids,
        shuffle_output_root_filename,
    )
    .await
    .infer_error()?;
    Ok(partition_files)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn shuffle_transformed_vectors(
    py: Python<'_>,
    unsorted_filenames: Vec<String>,
    dir_path: &str,
    ivf_centroids: PyArrowType<ArrayData>,
    shuffle_output_root_filename: &str,
) -> PyResult<Py<PyAny>> {
    let ivf_centroids = ivf_centroids.0;
    let ivf_centroids = FixedSizeListArray::from(ivf_centroids);

    let result = rt().block_on(
        None,
        do_shuffle_transformed_vectors(
            unsorted_filenames,
            dir_path,
            ivf_centroids,
            shuffle_output_root_filename,
        ),
    )?;

    match result {
        Ok(partition_files) => PyList::new(py, partition_files).map(|py_list| py_list.into()),
        Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(e.to_string())),
    }
}

/// The fragments of `dataset` whose every live row is in `row_ids` or has a
/// vector the index build leaves out.
///
/// Rows written after the vectors were transformed, or in fragments that were
/// not transformed, are missing from the shuffled files. Marking their
/// fragments as indexed would hide those rows from every vector search. With
/// stable row IDs, compaction can merge shuffled and unshuffled rows into one
/// fragment, so one shuffled row does not show that the whole fragment is.
/// The transform drops vectors that are null or not finite after cosine
/// normalization, and null or empty multivectors, which no indexed search
/// returns, so those rows do not leave their fragment unindexed.
async fn fragments_of_row_ids(
    dataset: &LanceDataset,
    column: &str,
    distance_type: DistanceType,
    row_ids: &RoaringTreemap,
) -> lance::Result<RoaringBitmap> {
    let projection = dataset.schema().project(&[column])?;
    let mut fragments = RoaringBitmap::new();
    for fragment in dataset.get_fragments() {
        let deletions = fragment.get_deletion_vector().await?;
        let physical_row_ids: Vec<u64> = if dataset.manifest.uses_stable_row_ids() {
            load_row_id_sequence(dataset, fragment.metadata())
                .await?
                .iter()
                .collect()
        } else {
            let base = (fragment.id() as u64) << 32;
            (0..fragment.physical_rows().await? as u64)
                .map(|offset| base + offset)
                .collect()
        };
        let missing: Vec<u32> = physical_row_ids
            .into_iter()
            .enumerate()
            .filter(|(offset, _)| {
                deletions
                    .as_ref()
                    .is_none_or(|deleted| !deleted.contains(*offset as u32))
            })
            .enumerate()
            .filter(|(_, (_, row_id))| !row_ids.contains(*row_id))
            .map(|(position, _)| position as u32)
            .collect();
        if !has_indexable_vector(&fragment, &missing, &projection, distance_type).await? {
            fragments.insert(fragment.id() as u32);
        }
    }
    Ok(fragments)
}

/// Rows read at a time, so the check does not decode a whole fragment's vectors.
const COVERAGE_CHECK_BATCH_ROWS: usize = 1024;

/// Whether any of the rows at `positions` has a vector the index build keeps.
async fn has_indexable_vector(
    fragment: &lance::dataset::fragment::FileFragment,
    positions: &[u32],
    projection: &Schema,
    distance_type: DistanceType,
) -> lance::Result<bool> {
    for chunk in positions.chunks(COVERAGE_CHECK_BATCH_ROWS) {
        let batch = fragment.take(chunk, projection).await?;
        if keeps_any_vector(&projected_vectors(batch.column(0).clone())?, distance_type)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The vector column of a projected nested column such as `item.vector`,
/// which the projection returns inside its parent structs. A vector whose
/// parent is null is null too, so the parents' nulls are carried down.
fn projected_vectors(mut array: ArrayRef) -> lance::Result<ArrayRef> {
    while let Some(parent) = array.as_struct_opt() {
        // The projection keeps only the field on the path to the vector.
        let child = parent.column(0);
        let nulls = NullBuffer::union(parent.nulls(), child.nulls());
        let data = child.to_data().into_builder().nulls(nulls).build()?;
        array = make_array(data);
    }
    Ok(array)
}

/// Applies the eligibility rule of the IVF transform: flatten multivectors,
/// normalize for cosine, then keep finite vectors.
fn keeps_any_vector(vectors: &ArrayRef, distance_type: DistanceType) -> lance::Result<bool> {
    let vectors = match vectors.data_type() {
        DataType::FixedSizeList(_, _) => vectors.as_fixed_size_list().clone(),
        DataType::List(_) => vectors
            .as_list::<i32>()
            .filter_garbage_nulls()
            .trimmed_values()
            .as_fixed_size_list()
            .clone(),
        // Not a shape the transform reads; keep the fragment searchable.
        _ => return Ok(true),
    };
    let vectors = if distance_type == DistanceType::Cosine {
        normalize_fsl(&vectors)?
    } else {
        vectors
    };
    Ok(is_finite(&vectors).true_count() > 0)
}

async fn do_load_shuffled_vectors(
    filenames: Vec<String>,
    dir_path: &str,
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    ivf_model: IvfModel,
    pq_model: ProductQuantizer,
) -> PyResult<()> {
    let (_, path) = storage_from_uri_or_path_no_options(dir_path).await?;
    let streams = IvfShuffler::load_partitioned_shuffles(&path, filenames)
        .await
        .infer_error()?;
    // Record which rows the shuffled files hold: the index covers only their
    // fragments, which need not be every fragment of the dataset now.
    let row_ids = Arc::new(Mutex::new(RoaringTreemap::new()));
    let streams = streams
        .into_iter()
        .map(|stream| {
            let row_ids = row_ids.clone();
            stream.inspect_ok(move |batch| {
                if let Some(ids) = batch.column_by_name(ROW_ID) {
                    let ids = ids.as_primitive::<UInt64Type>().values().iter().copied();
                    row_ids.lock().unwrap().extend(ids);
                }
            })
        })
        .collect::<Vec<_>>();

    let index_id = Uuid::new_v4();
    let distance_type = pq_model.distance_type;

    write_ivf_pq_file_from_existing_index(
        &dataset.ds,
        column,
        index_name,
        index_id,
        ivf_model,
        pq_model,
        streams,
    )
    .await
    .infer_error()?;

    let mut ds = dataset.ds.as_ref().clone();
    let index_dir = ds.indices_dir().clone().join(index_id.to_string());
    let storage = ds.storage(None).await.infer_error()?;
    let files = list_index_files_with_sizes(storage.as_ref(), &index_dir)
        .await
        .infer_error()?;
    let row_ids = std::mem::take(&mut *row_ids.lock().unwrap());
    let fragment_bitmap = fragments_of_row_ids(&ds, column, distance_type, &row_ids)
        .await
        .infer_error()?;
    let mut metadata = IndexMetadata {
        uuid: index_id,
        name: index_name.to_string(),
        fields: vec![ds.schema().field(column).unwrap().id],
        covering_fields: vec![],
        dataset_version: ds.manifest.version,
        fragment_bitmap: Some(fragment_bitmap),
        index_details: Some(Arc::new(
            prost_types::Any::from_msg(&lance_index::pb::VectorIndexDetails::default()).unwrap(),
        )),
        // The shuffled vectors this commits were written by
        // `compute_partitions`/`compute_pq_codes`, which name each row by its
        // logical row id, through a v1 writer that stores them unchanged. The
        // segment is labelled for that domain, not for the row addresses a
        // current build would store.
        index_version: IndexType::IvfPq.row_id_domain_version(),
        created_at: Some(Utc::now()),
        base_id: None,
        files: Some(files),
        column_group_id: None,
        content_digest: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    metadata.minor_version = lance::index::current_minor_version(&metadata).unwrap_or_default();
    ds.commit_existing_index_segments(index_name, column, vec![metadata])
        .await
        .infer_error()?;

    Ok(())
}

#[pyfunction]
#[pyo3(signature=(filenames, dir_path, dataset, column, ivf_centroids, pq_codebook, pq_dimension, num_subvectors, distance_type, index_name=None, num_bits=8))]
#[allow(clippy::too_many_arguments)]
pub fn load_shuffled_vectors(
    filenames: Vec<String>,
    dir_path: &str,
    dataset: &Dataset,
    column: &str,
    ivf_centroids: PyArrowType<ArrayData>,
    pq_codebook: PyArrowType<ArrayData>,
    pq_dimension: usize,
    num_subvectors: u32,
    distance_type: &str,
    index_name: Option<&str>,
    num_bits: u32,
) -> PyResult<()> {
    check_unscoped_index_build("IVF PQ shuffled write").infer_error()?;
    let mut default_idx_name = column.to_string();
    default_idx_name.push_str("_idx");
    let idx_name = index_name.unwrap_or(default_idx_name.as_str());

    let ivf_centroids = ivf_centroids.0;
    let ivf_centroids = FixedSizeListArray::from(ivf_centroids);

    let ivf_model = IvfModel {
        centroids: Some(ivf_centroids),
        offsets: vec![],
        lengths: vec![],
        loss: None,
    };

    let codebook = pq_codebook.0;
    let codebook = FixedSizeListArray::from(codebook);
    lance_index::vector::pq::validate_supplied_codebook(
        codebook.values().len(),
        pq_dimension,
        num_subvectors as usize,
        num_bits as usize,
    )
    .infer_error()?;
    let (_, value_type) =
        lance::index::vector::utils::get_vector_type(dataset.ds.schema(), column).infer_error()?;
    lance_index::vector::pq::validate_codebook_value_type(&codebook.value_type(), &value_type)
        .infer_error()?;

    let distance_type = parse_distance_type(distance_type)?;
    let pq_model = ProductQuantizer::new(
        num_subvectors as usize,
        num_bits,
        pq_dimension,
        codebook,
        distance_type,
    );

    rt().block_on(
        None,
        do_load_shuffled_vectors(
            filenames, dir_path, dataset, column, idx_name, ivf_model, pq_model,
        ),
    )?
}

#[pyclass(
    name = "IndexSegmentDescription",
    module = "lance.indices",
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyIndexSegmentDescription {
    /// The UUID of the index segment
    pub uuid: String,
    /// The dataset version at which the index segment was last updated
    pub dataset_version_at_last_update: u64,
    /// The fragment ids that are covered by the index segment
    pub fragment_ids: crate::bitmap::PyBitmap,
    /// The version of the index
    pub index_version: i32,
    /// The timestamp when the index segment was created
    pub created_at: Option<DateTime<Utc>>,
    /// The total size in bytes of all files in this segment
    /// (None for backward compatibility with indices created before file tracking)
    pub size_bytes: Option<u64>,
    /// The id of the dataset base path that stores this segment
    /// (None when the segment is stored in the dataset's default base path)
    pub base_id: Option<i64>,
    /// The ids of the fields whose values this segment carries.
    pub covering_fields: Vec<i32>,
    /// The column group that owns this segment, or `None` for a root/global segment.
    pub column_group_id: Option<u32>,
    /// Content digest (BLAKE3-256, 32 bytes) of the segment's file entries, or
    /// `None` for legacy/imported segments that record no content identity.
    pub content_digest: Option<Vec<u8>>,
    /// Files and sizes recorded for this segment, or `None` when older writers
    /// did not record them. Each file carries its own content digest when known.
    pub files: Option<Vec<Py<PyAny>>>,
}

impl PyIndexSegmentDescription {
    pub fn from_metadata(
        py: Python<'_>,
        segment: &lance_table::format::IndexMetadata,
    ) -> PyResult<Self> {
        let fragment_ids =
            crate::bitmap::PyBitmap::new(segment.fragment_bitmap.clone().unwrap_or_default());
        let size_bytes = segment.total_size_bytes();
        let files = match &segment.files {
            Some(files) => Some(
                files
                    .iter()
                    .map(|file| PyLance(file).into_py_any(py))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };

        Ok(Self {
            uuid: segment.uuid.to_string(),
            dataset_version_at_last_update: segment.dataset_version,
            fragment_ids,
            index_version: segment.index_version,
            created_at: segment.created_at,
            size_bytes,
            base_id: segment.base_id.map(|id| id as i64),
            covering_fields: segment.covering_fields.clone(),
            column_group_id: segment.column_group_id,
            content_digest: segment.content_digest.clone(),
            files,
        })
    }

    pub fn __repr__(&self) -> String {
        format!(
            "IndexSegmentDescription(uuid={}, dataset_version_at_last_update={}, fragment_ids={}, index_version={}, created_at={:?}, size_bytes={:?}, base_id={:?}, covering_fields={:?}, column_group_id={:?}, content_digest={:?}, files={:?})",
            self.uuid,
            self.dataset_version_at_last_update,
            self.fragment_ids.__repr__(),
            self.index_version,
            self.created_at,
            self.size_bytes,
            self.base_id,
            self.covering_fields,
            self.column_group_id,
            self.content_digest,
            self.files.as_ref().map(|files| files.len())
        )
    }
}

#[pyclass(name = "IndexDescription", module = "lance.indices", get_all)]
pub struct PyIndexDescription {
    /// The name of the index
    pub name: String,
    /// The full type URL of the index
    pub type_url: String,
    /// The short type of the index (may not be unique)
    pub index_type: String,
    /// The ids of the fields that the index is built on
    pub fields: Vec<u32>,
    /// The full paths of the fields that the index is built on
    /// (dotted, with backtick-quoted segments for non-identifier names)
    pub field_names: Vec<String>,
    /// The number of rows indexed by the index
    pub num_rows_indexed: u64,
    /// The details of the index
    pub details: PyJson,
    /// The segments of the index
    pub segments: Vec<PyIndexSegmentDescription>,
    /// The total size in bytes of all files across all segments
    /// (None for backward compatibility with indices created before file tracking)
    pub total_size_bytes: Option<u64>,
    /// Owning column group id when every segment of this logical index is owned
    /// by the same group; `None` for root/global indices and mixed owners.
    pub column_group_id: Option<u32>,
    /// Content digest shared by every segment of this logical index, or `None`
    /// when the segments record no digest or disagree.
    pub content_digest: Option<Vec<u8>>,
}

impl PyIndexDescription {
    pub fn new(
        py: Python<'_>,
        index: &dyn IndexDescription,
        dataset: &LanceDataset,
    ) -> PyResult<Self> {
        let field_names = index
            .field_ids()
            .iter()
            .map(|field| {
                dataset
                    .schema()
                    .field_path_minimal(*field as i32)
                    .unwrap_or_else(|_| "<unknown>".to_string())
            })
            .collect();

        let segments = index
            .metadata()
            .iter()
            .map(|segment| PyIndexSegmentDescription::from_metadata(py, segment))
            .collect::<PyResult<Vec<_>>>()?;

        let details = index.details().unwrap_or_else(|_| "{}".to_string());
        let column_group_id = uniform_owner(index.metadata());
        let content_digest = uniform_content_digest(index.metadata());

        Ok(Self {
            name: index.name().to_string(),
            fields: index.field_ids().to_vec(),
            field_names,
            index_type: index.index_type().to_string(),
            segments,
            type_url: index.type_url().to_string(),
            num_rows_indexed: index.rows_indexed(),
            details: PyJson(details),
            total_size_bytes: index.total_size_bytes(),
            column_group_id,
            content_digest,
        })
    }
}

/// The owning group id when every segment has the same explicit owner.
///
/// Root/global segments all have `None`, which is also what a mixed-owner
/// logical index reports: ownership at the logical level is only exposed when
/// it is unambiguous.
fn uniform_owner(segments: &[IndexMetadata]) -> Option<u32> {
    let mut owners = segments.iter().map(|segment| segment.column_group_id);
    match owners.next() {
        Some(Some(group_id)) if owners.all(|owner| owner == Some(group_id)) => Some(group_id),
        _ => None,
    }
}

/// The content digest shared by every segment, when they all record the same
/// digest. Multi-segment logical indices may otherwise have per-segment digests.
fn uniform_content_digest(segments: &[IndexMetadata]) -> Option<Vec<u8>> {
    let first = segments.first()?.content_digest.as_ref()?;
    segments
        .iter()
        .all(|segment| segment.content_digest.as_ref() == Some(first))
        .then(|| first.clone())
}

#[pymethods]
impl PyIndexDescription {
    pub fn __repr__(&self) -> String {
        let mut repr = format!(
            "IndexDescription(name='{}', type_url='{}', num_rows_indexed={}, fields={:?}, field_names={:?}, num_segments={}",
            self.name,
            self.type_url,
            self.num_rows_indexed,
            self.fields,
            self.field_names,
            self.segments.len()
        );
        if let Some(byte_size) = self.total_size_bytes {
            write!(repr, ", total_size_bytes={}", byte_size).unwrap();
        }
        repr.push(')');
        repr
    }
}

/// Recorded facts for one named index at a pinned dataset version.
#[pyclass(
    name = "IndexScanStatistics",
    module = "lance.indices",
    frozen,
    get_all
)]
pub struct PyIndexScanStatistics {
    dataset_version: u64,
    fragment_count: u64,
    live_rows: Option<u64>,
    deleted_rows: Option<u64>,
    total_data_bytes: Option<u64>,
    index_name: String,
    keyed_field_ids: Vec<i32>,
    covering_field_ids: Vec<i32>,
    type_url: Option<String>,
    index_type: Option<String>,
    metric_type: Option<String>,
    details: Option<PyJson>,
    total_index_bytes: Option<u64>,
    coverage: Option<PyIndexScanCoverage>,
    index_entry_count: Option<PyIndexScanEntryCount>,
    segments: Vec<PyIndexScanSegmentStatistics>,
}

impl From<IndexScanStatistics> for PyIndexScanStatistics {
    fn from(stats: IndexScanStatistics) -> Self {
        Self {
            dataset_version: stats.dataset_version,
            fragment_count: stats.fragment_count,
            live_rows: stats.live_rows,
            deleted_rows: stats.deleted_rows,
            total_data_bytes: stats.total_data_bytes,
            index_name: stats.index_name,
            keyed_field_ids: stats.keyed_field_ids,
            covering_field_ids: stats.covering_field_ids,
            type_url: stats.type_url,
            index_type: stats.index_type,
            metric_type: stats.metric_type.map(|metric| metric.to_string()),
            details: stats.details.map(|details| PyJson(details.to_string())),
            total_index_bytes: stats.total_index_bytes,
            coverage: stats.coverage.map(Into::into),
            index_entry_count: stats.index_entry_count.map(Into::into),
            segments: stats.segments.into_iter().map(Into::into).collect(),
        }
    }
}

/// Whole-fragment coverage and distinct physical slots requiring overlay replay.
#[pyclass(
    name = "IndexScanCoverage",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanCoverage {
    covered_fragment_count: u64,
    uncovered_fragment_ids: PyBitmap,
    covered_fragment_live_rows: Option<u64>,
    uncovered_fragment_live_rows: Option<u64>,
    covered_data_bytes: Option<u64>,
    uncovered_data_bytes: Option<u64>,
    covered_live_row_ratio: Option<f64>,
    overlay_stale_row_slots: u64,
    missing_live_rows: Option<u64>,
}

impl From<IndexScanCoverage> for PyIndexScanCoverage {
    fn from(coverage: IndexScanCoverage) -> Self {
        Self {
            covered_fragment_count: coverage.covered_fragment_count,
            uncovered_fragment_ids: PyBitmap::new(coverage.uncovered_fragment_ids),
            covered_fragment_live_rows: coverage.covered_fragment_live_rows,
            uncovered_fragment_live_rows: coverage.uncovered_fragment_live_rows,
            covered_data_bytes: coverage.covered_data_bytes,
            uncovered_data_bytes: coverage.uncovered_data_bytes,
            covered_live_row_ratio: coverage.covered_live_row_ratio,
            overlay_stale_row_slots: coverage.overlay_stale_row_slots,
            missing_live_rows: coverage.missing_live_rows,
        }
    }
}

/// Recorded facts for a single segment. Fragment coverage can overlap across segments.
#[pyclass(
    name = "IndexScanSegmentStatistics",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanSegmentStatistics {
    uuid: String,
    index_version: i32,
    created_at: Option<DateTime<Utc>>,
    base_id: Option<u32>,
    dataset_version_at_last_update: u64,
    size_bytes: Option<u64>,
    index_type: Option<String>,
    metric_type: Option<String>,
    details: Option<PyJson>,
    covered_fragment_ids: Option<PyBitmap>,
    covered_fragment_live_rows: Option<u64>,
    covered_fragment_deleted_rows: Option<u64>,
    ivf: Option<PyIndexScanIvfStatistics>,
    index_entry_count: Option<PyIndexScanEntryCount>,
    scalar: Option<PyIndexScanScalarStatistics>,
    fts: Option<PyIndexScanFtsStatistics>,
    hnsw: Option<PyIndexScanHnswStatistics>,
}

impl From<IndexScanSegmentStatistics> for PyIndexScanSegmentStatistics {
    fn from(segment: IndexScanSegmentStatistics) -> Self {
        Self {
            uuid: segment.uuid.to_string(),
            index_version: segment.index_version,
            created_at: segment.created_at,
            base_id: segment.base_id,
            dataset_version_at_last_update: segment.dataset_version_at_last_update,
            size_bytes: segment.size_bytes,
            index_type: segment.index_type,
            metric_type: segment.metric_type.map(|metric| metric.to_string()),
            details: segment.details.map(|details| PyJson(details.to_string())),
            covered_fragment_ids: segment.covered_fragment_ids.map(PyBitmap::new),
            covered_fragment_live_rows: segment.covered_fragment_live_rows,
            covered_fragment_deleted_rows: segment.covered_fragment_deleted_rows,
            ivf: segment.ivf.map(Into::into),
            index_entry_count: segment.index_entry_count.map(Into::into),
            scalar: segment.scalar.map(PyIndexScanScalarStatistics),
            fts: segment.fts.map(Into::into),
            hnsw: segment.hnsw.map(Into::into),
        }
    }
}

/// Physical HNSW graph summaries keyed by IVF partition ID.
#[pyclass(
    name = "IndexScanHnswStatistics",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanHnswStatistics {
    partitions: BTreeMap<u32, PyIndexScanHnswPartitionStatistics>,
}

impl From<IndexScanHnswStatistics> for PyIndexScanHnswStatistics {
    fn from(stats: IndexScanHnswStatistics) -> Self {
        Self {
            partitions: stats
                .partitions
                .into_iter()
                .map(|(id, graph)| {
                    (
                        id,
                        PyIndexScanHnswPartitionStatistics {
                            num_nodes: graph.num_nodes,
                            num_levels: graph.num_levels,
                            max_level: graph.max_level,
                        },
                    )
                })
                .collect(),
        }
    }
}

/// Physical counts from a partition's HNSW graph.
#[pyclass(
    name = "IndexScanHnswPartitionStatistics",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanHnswPartitionStatistics {
    num_nodes: u64,
    num_levels: u64,
    max_level: Option<u64>,
}

/// Stored vector entry counts and optional encoded bytes in partition-ID order.
#[pyclass(
    name = "IndexScanIvfStatistics",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanIvfStatistics {
    indexed_vector_entries: u64,
    num_partitions: u64,
    partition_entry_counts: Vec<u64>,
    partition_bytes: Option<Vec<u64>>,
}

impl From<IndexScanIvfStatistics> for PyIndexScanIvfStatistics {
    fn from(layout: IndexScanIvfStatistics) -> Self {
        Self {
            indexed_vector_entries: layout.indexed_vector_entries,
            num_partitions: layout.num_partitions,
            partition_entry_counts: layout.partition_entry_counts,
            partition_bytes: layout.partition_bytes,
        }
    }
}

/// Exact number of stored entries in a single unit.
#[pyclass(
    name = "IndexScanEntryCount",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanEntryCount {
    count: u64,
    unit: &'static str,
}

impl From<IndexScanEntryCount> for PyIndexScanEntryCount {
    fn from(entries: IndexScanEntryCount) -> Self {
        Self {
            count: entries.count,
            unit: match entries.unit {
                IndexScanEntryUnit::BTreeRow => "btree_row",
                IndexScanEntryUnit::BitmapRowMembership => "bitmap_row_membership",
                IndexScanEntryUnit::FtsDocument => "fts_document",
                IndexScanEntryUnit::LabelListMembership => "label_list_membership",
                IndexScanEntryUnit::NGramPosting => "ngram_posting",
                IndexScanEntryUnit::RTreeItem => "rtree_item",
                IndexScanEntryUnit::MinHashSignature => "minhash_signature",
                _ => "unknown",
            },
        }
    }
}

/// Physical scalar lookup and summary statistics.
#[pyclass(
    name = "IndexScanScalarStatistics",
    module = "lance.indices",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanScalarStatistics(IndexScanScalarStatistics);

#[pymethods]
impl PyIndexScanScalarStatistics {
    #[getter]
    fn min(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .min
            .clone()
            .map(|value| scalar_value_to_py(py, value))
            .transpose()
    }

    #[getter]
    fn max(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .max
            .clone()
            .map(|value| scalar_value_to_py(py, value))
            .transpose()
    }

    #[getter]
    fn num_pages(&self) -> Option<u64> {
        self.0.num_pages
    }

    #[getter]
    fn num_bitmaps(&self) -> Option<u64> {
        self.0.num_bitmaps
    }

    #[getter]
    fn num_blocks(&self) -> Option<u64> {
        self.0.num_blocks
    }

    #[getter]
    fn expected_items_per_block(&self) -> Option<u64> {
        self.0.expected_items_per_block
    }

    #[getter]
    fn target_false_positive_probability(&self) -> Option<f64> {
        self.0.target_false_positive_probability
    }

    #[getter]
    fn zone_count(&self) -> Option<u64> {
        self.0.zone_count
    }

    #[getter]
    fn null_count(&self) -> Option<u64> {
        self.0.null_count
    }

    #[getter]
    fn nan_count(&self) -> Option<u64> {
        self.0.nan_count
    }

    #[getter]
    fn distinct_value_count(&self) -> Option<u64> {
        self.0.distinct_value_count
    }

    #[getter]
    fn num_labels(&self) -> Option<u64> {
        self.0.num_labels
    }

    #[getter]
    fn has_null_element_bitmap(&self) -> Option<bool> {
        self.0.has_null_element_bitmap
    }

    #[getter]
    fn has_null_list_bitmap(&self) -> Option<bool> {
        self.0.has_null_list_bitmap
    }

    #[getter]
    fn num_ngrams(&self) -> Option<u64> {
        self.0.num_ngrams
    }

    #[getter]
    fn num_items(&self) -> Option<u64> {
        self.0.num_items
    }

    #[getter]
    fn page_size(&self) -> Option<u64> {
        self.0.page_size
    }

    #[getter]
    fn bbox_min(&self) -> Option<[f64; 2]> {
        self.0.bbox_min
    }

    #[getter]
    fn bbox_max(&self) -> Option<[f64; 2]> {
        self.0.bbox_max
    }

    #[getter]
    fn num_hashes(&self) -> Option<u64> {
        self.0.num_hashes
    }

    #[getter]
    fn num_bands(&self) -> Option<u64> {
        self.0.num_bands
    }

    #[getter]
    fn shingle_size(&self) -> Option<u64> {
        self.0.shingle_size
    }

    #[getter]
    fn num_signatures(&self) -> Option<u64> {
        self.0.num_signatures
    }
}

/// Stored full-text corpus measurements, including entries pending maintenance.
#[pyclass(
    name = "IndexScanFtsStatistics",
    module = "lance.indices",
    frozen,
    get_all,
    skip_from_py_object
)]
#[derive(Clone)]
struct PyIndexScanFtsStatistics {
    document_granularity: Option<&'static str>,
    num_documents: Option<u64>,
    vocab_size: Option<u64>,
    total_postings: Option<u64>,
    avg_document_length: Option<f64>,
}

impl From<IndexScanFtsStatistics> for PyIndexScanFtsStatistics {
    fn from(fts: IndexScanFtsStatistics) -> Self {
        Self {
            document_granularity: fts
                .document_granularity
                .map(|granularity| match granularity {
                    DocumentGranularity::Row => "row",
                    DocumentGranularity::ListElement => "list_element",
                }),
            num_documents: fts.num_documents,
            vocab_size: fts.vocab_size,
            total_postings: fts.total_postings,
            avg_document_length: fts.avg_document_length,
        }
    }
}

/// Physical posting statistics for an exact dictionary token.
#[pyclass(
    name = "IndexTermStatistics",
    module = "lance.indices",
    frozen,
    get_all
)]
pub struct PyIndexTermStatistics {
    term: String,
    document_frequency: Option<u64>,
    posting_bytes: Option<u64>,
}

impl From<IndexTermStatistics> for PyIndexTermStatistics {
    fn from(stats: IndexTermStatistics) -> Self {
        Self {
            term: stats.term,
            document_frequency: stats.document_frequency,
            posting_bytes: stats.posting_bytes,
        }
    }
}

#[pyclass(name = "IndexLabelStatistics", module = "lance.indices", frozen)]
pub struct PyIndexLabelStatistics(pub IndexLabelStatistics);

#[pymethods]
impl PyIndexLabelStatistics {
    #[getter]
    fn label(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        scalar_value_to_py(py, self.0.label.clone())
    }

    #[getter]
    fn row_count(&self) -> Option<u64> {
        self.0.row_count
    }

    #[getter]
    fn serialized_bitmap_bytes(&self) -> Option<u64> {
        self.0.serialized_bitmap_bytes
    }
}

#[pyclass(
    name = "IndexNGramStatistics",
    module = "lance.indices",
    frozen,
    get_all
)]
pub struct PyIndexNGramStatistics {
    ngram: String,
    document_frequency: Option<u64>,
    serialized_posting_bytes: Option<u64>,
}

impl From<IndexNGramStatistics> for PyIndexNGramStatistics {
    fn from(stats: IndexNGramStatistics) -> Self {
        Self {
            ngram: stats.ngram,
            document_frequency: stats.document_frequency,
            serialized_posting_bytes: stats.serialized_posting_bytes,
        }
    }
}

pub fn register_indices(py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let indices = PyModule::new(py, "indices")?;
    indices.add_wrapped(wrap_pyfunction!(train_ivf_model))?;
    indices.add_wrapped(wrap_pyfunction!(train_pq_model))?;
    indices.add_wrapped(wrap_pyfunction!(build_rq_model))?;
    indices.add_wrapped(wrap_pyfunction!(transform_vectors))?;
    indices.add_wrapped(wrap_pyfunction!(shuffle_transformed_vectors))?;
    indices.add_wrapped(wrap_pyfunction!(load_shuffled_vectors))?;
    indices.add_class::<PyIvfModel>()?;
    indices.add_class::<PyIndexConfig>()?;
    indices.add_class::<PyIndexSegment>()?;
    indices.add_class::<PyIndexDescription>()?;
    indices.add_class::<scalar::PyScalarIndexEvaluation>()?;
    indices.add_class::<PyIndexScanStatistics>()?;
    indices.add_class::<PyIndexScanCoverage>()?;
    indices.add_class::<PyIndexScanSegmentStatistics>()?;
    indices.add_class::<PyIndexScanIvfStatistics>()?;
    indices.add_class::<PyIndexScanEntryCount>()?;
    indices.add_class::<PyIndexScanScalarStatistics>()?;
    indices.add_class::<PyIndexScanFtsStatistics>()?;
    indices.add_class::<PyIndexTermStatistics>()?;
    indices.add_class::<PyIndexLabelStatistics>()?;
    indices.add_class::<PyIndexNGramStatistics>()?;
    indices.add_class::<PyIndexScanHnswStatistics>()?;
    indices.add_class::<PyIndexScanHnswPartitionStatistics>()?;
    indices.add_class::<PyIndexSegmentDescription>()?;
    indices.add_class::<partition_artifact::PyPartitionArtifactBuilder>()?;
    indices.add_wrapped(wrap_pyfunction!(get_ivf_model))?;
    m.add_submodule(&indices)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path, process::Command};

    use arrow_array::{RecordBatch, RecordBatchIterator, types::Float32Type};
    use lance::{
        IndexBuildCoordinatorConfig, IndexBuildOptions, IndexBuildResources,
        configure_index_build_coordinator, index_build_process_stats,
    };
    use lance_core::utils::tempfile::TempStrDir;
    use lance_table::format::IndexFile;
    use pyo3::exceptions::PyNotImplementedError;

    use super::*;

    async fn index_files(dataset: &LanceDataset) -> Vec<IndexFile> {
        let storage = dataset.storage(None).await.unwrap();
        let mut files = list_index_files_with_sizes(&storage, &dataset.indices_dir())
            .await
            .unwrap();
        files.sort_unstable_by(|left, right| left.path.cmp(&right.path));
        files
    }

    #[test]
    fn shuffled_vectors_admission() {
        const CHILD: &str = "LANCE_TEST_PYTHON_SHUFFLED_VECTORS_ADMISSION";
        if std::env::var_os(CHILD).is_none() {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "indices::tests::shuffled_vectors_admission"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        Python::initialize();
        let directory = TempStrDir::default();
        let uri = directory.as_ref();
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..16).map(|row| Some([Some(row as f32), Some(-2.0 * row as f32)])),
            2,
        );
        let batch = RecordBatch::try_from_iter([("vector", Arc::new(vectors.clone()) as ArrayRef)])
            .unwrap();
        let schema = batch.schema();
        rt().block_on(
            None,
            LanceDataset::write(RecordBatchIterator::new([Ok(batch)], schema), uri, None),
        )
        .unwrap()
        .unwrap();
        let dataset = Python::attach(|py| {
            py.get_type::<Dataset>()
                .call1((uri,))
                .unwrap()
                .extract::<Dataset>()
                .unwrap()
        });
        fs::create_dir(Path::new(uri).join("_indices")).unwrap();
        let before_files = rt().block_on(None, index_files(&dataset.ds)).unwrap();
        let before_version = dataset.ds.version().version;

        const GRANT: usize = 1 << 20;
        let mut config = IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: GRANT,
            default_memory_limit_bytes: GRANT,
            max_queued_builds: 1,
        };
        config.total_memory_limit_bytes += config.overhead_bytes().unwrap();
        configure_index_build_coordinator(config).unwrap();
        let _held = rt()
            .block_on(
                None,
                IndexBuildResources::acquire(
                    IndexBuildOptions::default(),
                    dataset.ds.session().shared_spill_store(),
                ),
            )
            .unwrap()
            .unwrap();
        let before = index_build_process_stats().unwrap();
        assert_eq!(before.admission.active_builds, 1);
        assert_eq!(before.admission.granted_memory_bytes, GRANT);
        assert_eq!(before.admission.queued_builds, 0);

        let centroids = vectors.slice(0, 1);
        for dir_path in [uri, "unregistered-shuffle-test://root"] {
            let error = load_shuffled_vectors(
                vec!["missing-shuffle.lance".to_owned()],
                dir_path,
                &dataset,
                "vector",
                PyArrowType(centroids.to_data()),
                PyArrowType(vectors.to_data()),
                2,
                2,
                "l2",
                None,
                4,
            )
            .unwrap_err();
            Python::attach(|py| {
                assert!(error.is_instance_of::<PyNotImplementedError>(py), "{error}")
            });
            assert!(
                error.to_string().contains("IVF PQ shuffled write"),
                "{error}"
            );
            assert_eq!(index_build_process_stats().unwrap(), before);
        }

        let reopened = rt()
            .block_on(None, LanceDataset::open(uri))
            .unwrap()
            .unwrap();
        assert_eq!(reopened.version().version, before_version);
        assert_eq!(
            rt().block_on(None, index_files(&reopened)).unwrap(),
            before_files
        );
    }
}
