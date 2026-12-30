// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance::dataset::ReadSnapshot;
use pyo3::{IntoPyObjectExt, exceptions::PyValueError, prelude::*};

/// Identifies the version of a dataset that a reader saw.
///
/// Created by :py:meth:`lance.LanceDataset.read_snapshot`. Pass it as
/// ``read_version`` to :py:meth:`lance.LanceDataset.commit`. It can be pickled
/// and sent to another process.
#[pyclass(name = "ReadSnapshot", module = "lance", frozen, eq)]
#[derive(PartialEq)]
pub struct PyReadSnapshot(pub(crate) ReadSnapshot);

#[pymethods]
impl PyReadSnapshot {
    /// int : The dataset version that was read.
    #[getter]
    fn version(&self) -> u64 {
        self.0.version()
    }

    /// Optional[str] : The branch that was read, or ``None`` for main.
    #[getter]
    fn branch(&self) -> Option<&str> {
        self.0.branch()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let branch = self.0.branch().into_bound_py_any(py)?.repr()?;
        Ok(format!(
            "ReadSnapshot(version={}, branch={})",
            self.0.version(),
            branch
        ))
    }

    #[staticmethod]
    fn _from_json(json: &str) -> PyResult<Self> {
        serde_json::from_str(json)
            .map(Self)
            .map_err(|err| PyValueError::new_err(format!("Could not load ReadSnapshot: {err}")))
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (String,))> {
        let json = serde_json::to_string(&self.0)
            .map_err(|err| PyValueError::new_err(format!("Could not dump ReadSnapshot: {err}")))?;
        Ok((
            py.get_type::<Self>().getattr("_from_json")?.unbind(),
            (json,),
        ))
    }
}
