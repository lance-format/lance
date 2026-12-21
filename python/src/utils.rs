// Copyright 2023 Lance Developers.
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

use std::sync::Arc;

use crate::file::object_store_from_uri_or_path;
use crate::rt;
use arrow::compute::concat;
use arrow::datatypes::Float32Type;
use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::{Array, FixedSizeListArray, Float32Array, UInt32Array, cast::AsArray};
use arrow_data::ArrayData;
use arrow_schema::DataType;
use lance::Result;
use lance::datatypes::Schema;
use lance_arrow::FixedSizeListArrayExt;
use lance_file::versions::v1::writer::FileWriter as V1FileWriter;
use lance_index::vector::hnsw::{HNSW, builder::HnswBuildParams};
use lance_index::vector::kmeans::{
    KMeans as LanceKMeans, KMeansAlgoFloat, KMeansParams, compute_partitions,
};
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_linalg::distance::DistanceType;
use lance_linalg::kernels::normalize_fsl_owned;
use lance_table::io::manifest::ManifestDescribing;
use pyo3::intern;
use pyo3::types::PyNone;
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyIOError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyIterator,
};

/// Parse a user-supplied distance metric with the shared Rust parser.
pub(crate) fn parse_distance_type(distance_type: &str) -> PyResult<DistanceType> {
    DistanceType::try_from(distance_type).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A wrapper around a JSON string that converts to a Python object
/// using json.loads when marshalling to Python.
#[derive(Debug, Clone)]
pub struct PyJson(pub String);

impl<'py> IntoPyObject<'py> for PyJson {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        let json_module = py.import("json")?;
        json_module.call_method1("loads", (self.0,))
    }
}

#[pyclass(name = "_KMeans")]
pub struct KMeans {
    /// Number of clusters
    k: usize,

    /// Metric type
    metric_type: DistanceType,

    max_iters: u32,

    /// A trained KMean model. This is set after calling `fit`.
    trained_kmeans: Option<LanceKMeans>,
}

/// Cosine is trained and assigned as L2 over unit-length vectors, the way the
/// index build path does it. The float kmeans dispatch itself does not take
/// cosine, so the vectors have to be normalized on the way in.
fn kmeans_metric(metric_type: DistanceType) -> DistanceType {
    match metric_type {
        DistanceType::Cosine => DistanceType::L2,
        other => other,
    }
}

fn normalize_for_cosine(
    metric_type: DistanceType,
    vectors: FixedSizeListArray,
) -> PyResult<FixedSizeListArray> {
    if metric_type != DistanceType::Cosine {
        return Ok(vectors);
    }
    normalize_fsl_owned(vectors)
        .map_err(|e| PyValueError::new_err(format!("Error normalizing cosine input: {}", e)))
}

#[pymethods]
impl KMeans {
    #[new]
    #[pyo3(signature = (k, metric_type="l2", max_iters=50, centroids_arr=None))]
    fn new(
        k: usize,
        metric_type: &str,
        max_iters: u32,
        centroids_arr: Option<&Bound<PyAny>>,
    ) -> PyResult<Self> {
        let metric_type: DistanceType = metric_type
            .try_into()
            .map_err(|e| PyValueError::new_err(format!("Invalid metric_type: {}", e)))?;
        let trained_kmeans = if let Some(arr) = centroids_arr {
            let data = ArrayData::from_pyarrow_bound(arr)?;
            if !matches!(data.data_type(), DataType::FixedSizeList(_, _)) {
                return Err(PyValueError::new_err("Must be a FixedSizeList"));
            }
            // Not normalized: these are centroids, which is model state, not
            // input data. A cosine fit leaves its centroids as means of unit
            // vectors, so normalizing them here would move every prediction
            // away from the model they were taken from.
            let fixed_size_arr = FixedSizeListArray::from(data);
            let params = KMeansParams {
                distance_type: kmeans_metric(metric_type),
                max_iters,
                ..Default::default()
            };
            let kmeans =
                LanceKMeans::new_with_params(&fixed_size_arr, k, &params).map_err(|e| {
                    PyRuntimeError::new_err(format!(
                        "Error initialing KMeans from existing centroids: {}",
                        e
                    ))
                })?;
            Some(kmeans)
        } else {
            None
        };
        Ok(Self {
            k,
            metric_type,
            max_iters,
            trained_kmeans,
        })
    }

    /// Train the model
    fn fit(&mut self, _py: Python, arr: &Bound<PyAny>) -> PyResult<()> {
        let data = ArrayData::from_pyarrow_bound(arr)?;
        if !matches!(data.data_type(), DataType::FixedSizeList(_, _)) {
            return Err(PyValueError::new_err("Must be a FixedSizeList"));
        }
        let fixed_size_arr =
            normalize_for_cosine(self.metric_type, FixedSizeListArray::from(data))?;
        let params = KMeansParams {
            distance_type: kmeans_metric(self.metric_type),
            max_iters: self.max_iters,
            ..Default::default()
        };
        let kmeans = LanceKMeans::new_with_params(&fixed_size_arr, self.k, &params)
            .map_err(|e| PyRuntimeError::new_err(format!("Error training KMeans: {}", e)))?;
        self.trained_kmeans = Some(kmeans);
        Ok(())
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        array: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(kmeans) = self.trained_kmeans.as_ref() else {
            return Err(PyRuntimeError::new_err("KMeans must fit (train) first"));
        };
        let data = ArrayData::from_pyarrow_bound(array)?;
        if !matches!(data.data_type(), DataType::FixedSizeList(_, _)) {
            return Err(PyValueError::new_err("Must be a FixedSizeList"));
        }
        let fixed_size_arr = FixedSizeListArray::from(data);
        if kmeans.dimension != fixed_size_arr.value_length() as usize {
            return Err(PyValueError::new_err(format!(
                "Dimension mismatch: kmean model {} != data {}",
                kmeans.dimension,
                fixed_size_arr.value_length()
            )));
        };
        if !matches!(fixed_size_arr.value_type(), DataType::Float32) {
            return Err(PyValueError::new_err("Must be a FixedSizeList of Float32"));
        };
        // The model was trained over unit-length vectors for cosine, so the
        // query has to be normalized the same way before it is assigned.
        let fixed_size_arr = normalize_for_cosine(self.metric_type, fixed_size_arr)?;
        let values = fixed_size_arr.values().as_primitive();
        let centroids = kmeans.centroids.as_primitive();
        let dim = kmeans.dimension;
        let (mut cluster_ids, _) = compute_partitions::<Float32Type, KMeansAlgoFloat<Float32Type>>(
            centroids,
            values,
            dim,
            kmeans.distance_type,
        );
        // The distance kernel sees raw coordinates, including placeholders under nulls.
        let nulls = values.nulls().filter(|n| n.null_count() > 0);
        if fixed_size_arr.null_count() > 0 || nulls.is_some() {
            for (row, id) in cluster_ids.iter_mut().enumerate() {
                if fixed_size_arr.is_null(row)
                    || nulls.is_some_and(|n| n.slice(row * dim, dim).null_count() > 0)
                {
                    *id = None;
                }
            }
        }
        UInt32Array::from(cluster_ids).into_data().to_pyarrow(py)
    }

    fn centroids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(kmeans) = self.trained_kmeans.as_ref() {
            let centroids: Float32Array = kmeans.centroids.as_primitive().clone();
            let fixed_size_arr =
                FixedSizeListArray::try_new_from_values(centroids, kmeans.dimension as i32)
                    .map_err(|e| {
                        PyRuntimeError::new_err(format!(
                            "Error converting centroids to FixedSizeListArray: {}",
                            e
                        ))
                    })?;
            fixed_size_arr.into_data().to_pyarrow(py)
        } else {
            Ok(PyNone::get(py).to_owned().into_any())
        }
    }
}

#[pyclass(name = "_Hnsw")]
pub struct Hnsw {
    hnsw: lance_index::vector::hnsw::HNSW,
    vectors: Arc<dyn Array>,
}

#[pymethods]
impl Hnsw {
    #[staticmethod]
    #[pyo3(signature = (
        vectors_array,
        max_level=7,
        m=20,
        ef_construction=100,
        distance_type="l2",
    ))]
    fn build(
        vectors_array: &Bound<PyIterator>,
        max_level: u16,
        m: usize,
        ef_construction: usize,
        distance_type: &str,
    ) -> PyResult<Self> {
        let params = HnswBuildParams::default()
            .max_level(max_level)
            .num_edges(m)
            .ef_construction(ef_construction);

        let mut data: Vec<Arc<dyn Array>> = Vec::new();
        for vectors in vectors_array {
            let vectors = ArrayData::from_pyarrow_bound(&vectors?)?;
            if !matches!(vectors.data_type(), DataType::FixedSizeList(_, _)) {
                return Err(PyValueError::new_err("Must be a FixedSizeList"));
            }
            data.push(Arc::new(FixedSizeListArray::from(vectors)));
        }
        let array_refs = data.iter().map(|a| a.as_ref()).collect::<Vec<_>>();
        let vectors = concat(&array_refs).map_err(|e| PyIOError::new_err(e.to_string()))?;
        std::mem::drop(data);

        let dt = parse_distance_type(distance_type)?;

        let hnsw = rt()
            .runtime
            .block_on(params.build(vectors.clone(), dt))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { hnsw, vectors })
    }

    #[pyo3(signature = (file_path))]
    fn to_lance_file(&self, py: Python, file_path: &str) -> PyResult<()> {
        let (object_store, path) =
            rt().block_on(Some(py), object_store_from_uri_or_path(file_path, None))??;
        let mut writer = rt()
            .block_on(
                Some(py),
                V1FileWriter::<ManifestDescribing>::try_new(
                    &object_store,
                    &path,
                    Schema::try_from(HNSW::schema().as_ref())
                        .map_err(|e| PyIOError::new_err(e.to_string()))?,
                    &Default::default(),
                ),
            )?
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        rt().block_on(Some(py), async {
            let batch = self.hnsw.to_batch()?;
            let metadata = batch.schema_ref().metadata().clone();
            writer.write(&[batch]).await?;
            writer.finish_with_metadata(&metadata).await?;
            Result::Ok(())
        })?
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(())
    }

    fn vectors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.vectors.to_data().to_pyarrow(py)
    }
}

/// A newtype wrapper for a Lance type.
///
/// This is used for types that have a corresponding dataclass in Python.
pub struct PyLance<T>(pub T);

/// Extract a Vec of PyLance types from a Python object.
pub fn extract_vec<'py, T>(ob: &Bound<'py, PyAny>) -> PyResult<Vec<T>>
where
    PyLance<T>: FromPyObjectOwned<'py>,
{
    ob.extract::<Vec<PyLance<T>>>()
        .map(|v| v.into_iter().map(|t| t.0).collect())
}

/// Export a Vec of Lance types to a Python object.
pub fn export_vec<'a, T>(py: Python<'a>, vec: &'a [T]) -> PyResult<Vec<Py<PyAny>>>
where
    PyLance<&'a T>: IntoPyObject<'a>,
{
    vec.iter()
        .map(|t| PyLance(t).into_py_any(py))
        .collect::<std::result::Result<Vec<_>, _>>()
}

pub fn class_name(ob: &Bound<'_, PyAny>) -> PyResult<String> {
    let full_name: String = ob
        .getattr(intern!(ob.py(), "__class__"))?
        .getattr(intern!(ob.py(), "__name__"))?
        .extract()?;
    match full_name.rsplit_once('.') {
        Some((_, name)) => Ok(name.to_string()),
        None => Ok(full_name),
    }
}

impl<'py> IntoPyObject<'py> for PyLance<&i32> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        self.0.into_bound_py_any(py)
    }
}
