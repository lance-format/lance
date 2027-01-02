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

use lance_namespace::error::{ErrorCode, NamespaceError};
use pyo3::{
    BoundObject, PyErr, PyResult, Python,
    exceptions::{PyIOError, PyNotImplementedError, PyRuntimeError, PyTimeoutError, PyValueError},
    types::{PyAnyMethods, PyModule},
};

use lance::Error as LanceError;

/// Per-reader error details retained before Arrow serializes the failure to text.
#[pyo3::pyclass(name = "_ScanErrorState", module = "lance.lance", skip_from_py_object)]
#[derive(Clone, Default)]
pub(crate) struct ScanErrorState {
    inner: std::sync::Arc<std::sync::Mutex<Option<(String, String)>>>,
}

impl ScanErrorState {
    pub(crate) fn record(&self, error: &LanceError) {
        // Only this code writes the slot, and no Python code runs while it is locked.
        let mut slot = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = Some((error.error_code().to_string(), error.to_string()));
    }
}

#[pyo3::pymethods]
impl ScanErrorState {
    fn take(&self) -> Option<(String, String)> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }
}

/// Keep the existing Python exception class while adding a structured native cause.
pub(crate) fn scan_error(py: Python<'_>, error: LanceError) -> PyErr {
    let result = PyValueError::new_err(error.to_string());
    let cause = PyModule::import(py, "lance.errors")
        .and_then(|module| module.getattr("ScanError"))
        .and_then(|class| class.call1((error.error_code(), error.to_string())))
        .map(PyErr::from_value);
    match cause {
        Ok(cause) => result.set_cause(py, Some(cause)),
        Err(error) => log::warn!("Failed to preserve scan error category: {error}"),
    }
    result
}

/// Return the `retryable` flag for a commit-conflict error.
///
/// Mirrors the Rust conflict contract: `RetryableCommitConflict`,
/// `CommitConflict` (commit-step retries exhausted, safe to retry) and
/// `TooMuchWriteContention` (conflict retries or `retry_timeout` exhausted)
/// are retryable; `IncompatibleTransaction` (a conflict retrying cannot fix)
/// is not.
fn commit_conflict_retryable(err: &LanceError) -> bool {
    match err {
        LanceError::RetryableCommitConflict { .. }
        | LanceError::CommitConflict { .. }
        | LanceError::TooMuchWriteContention { .. } => true,
        LanceError::IncompatibleTransaction { .. } => false,
        _ => false,
    }
}

/// Convert a commit-conflict `LanceError` to the Python `CommitConflictError`.
///
/// The `retryable` flag is carried as a typed attribute on the exception so
/// clients can drive retry loops without string-matching the message.
fn commit_conflict_error(py: Python<'_>, err: &LanceError, retryable: bool) -> PyErr {
    let message = err.to_string();
    match PyModule::import(py, "lance.commit") {
        Ok(module) => match module.getattr("CommitConflictError") {
            Ok(conflict_type) => match conflict_type.call1((message.clone(), retryable)) {
                Ok(instance) => PyErr::from_value(instance),
                Err(_) => PyIOError::new_err(message),
            },
            Err(_) => PyIOError::new_err(message),
        },
        Err(_) => PyIOError::new_err(message),
    }
}

/// Return the Python exception that user code (such as an `add_columns` UDF)
/// raised inside Lance, so it reaches the caller unchanged.
fn user_python_error(err: &LanceError) -> Option<PyErr> {
    let py_err = err.external_source()?.downcast_ref::<PyErr>()?;
    Some(Python::attach(|py| py_err.clone_ref(py)))
}

pub(crate) fn io_or_commit_conflict(err: LanceError) -> PyErr {
    if let Some(py_err) = user_python_error(&err) {
        return py_err;
    }
    match err.find_root() {
        root @ (LanceError::RetryableCommitConflict { .. }
        | LanceError::CommitConflict { .. }
        | LanceError::TooMuchWriteContention { .. }
        | LanceError::IncompatibleTransaction { .. }) => {
            Python::attach(|py| commit_conflict_error(py, root, commit_conflict_retryable(root)))
        }
        _ => PyIOError::new_err(err.to_string()),
    }
}

/// Try to convert a NamespaceError to the corresponding Python exception.
/// Returns the appropriate Python exception from lance_namespace.errors module.
fn namespace_error_to_pyerr(py: Python<'_>, ns_err: &NamespaceError) -> PyErr {
    let code = ns_err.code().as_u32();
    let message = ns_err.to_string();

    // Try to import the lance_namespace.errors module and use from_error_code
    match PyModule::import(py, "lance_namespace.errors") {
        Ok(module) => {
            match module.getattr("from_error_code") {
                Ok(from_error_code) => {
                    match from_error_code.call1((code, message.clone())) {
                        Ok(exc) => {
                            let exc = exc.into_bound();
                            // Throttling callers always get typed retry
                            // guidance: a timedelta when the server sent
                            // Retry-After and None otherwise, so one
                            // missing-value check covers both cases. PyO3
                            // converts Option<Duration> to timedelta or None.
                            if matches!(ns_err.code(), ErrorCode::Throttling) {
                                let _ = exc.setattr("retry_after", ns_err.retry_after());
                            }
                            // Create a PyErr from the exception object
                            PyErr::from_value(exc)
                        }
                        Err(_) => PyRuntimeError::new_err(format!(
                            "[NamespaceError code={}] {}",
                            code, message
                        )),
                    }
                }
                Err(_) => {
                    PyRuntimeError::new_err(format!("[NamespaceError code={}] {}", code, message))
                }
            }
        }
        Err(_) => {
            // lance_namespace module not available, use RuntimeError with code prefix
            PyRuntimeError::new_err(format!("[NamespaceError code={}] {}", code, message))
        }
    }
}

pub trait PythonErrorExt<T> {
    /// Convert to a python error based on the Lance error type
    fn infer_error(self) -> PyResult<T>;
    /// Preserve typed errors for duplicate appends, commit conflicts, and
    /// timeouts. Map other errors to PyIOError.
    fn io_or_timeout_error(self) -> PyResult<T>;
    /// Convert commit conflicts to `CommitConflictError`, otherwise PyIoError.
    ///
    /// Used by call sites that historically mapped every `lance::Error` to
    /// PyIoError but should surface commit conflicts distinctly.
    fn io_or_commit_conflict_error(self) -> PyResult<T>;
}

impl<T> PythonErrorExt<T> for std::result::Result<T, LanceError> {
    fn infer_error(self) -> PyResult<T> {
        let Err(err) = &self else {
            return Ok(self.unwrap());
        };
        if let Some(py_err) = user_python_error(err) {
            return Err(py_err);
        }
        // Classify by the root error so a coalesced `Error::Shared(..)` from a
        // shared cache/IO future maps to the same Python exception as the error
        // it wraps, rather than falling through to a generic RuntimeError.
        match err.find_root() {
            LanceError::InvalidInput { .. }
            | LanceError::NotFound { .. }
            | LanceError::RefNotFound { .. }
            | LanceError::VersionNotFound { .. } => Err(PyValueError::new_err(err.to_string())),
            LanceError::NotSupported { .. } => Err(PyNotImplementedError::new_err(err.to_string())),
            LanceError::IO { .. } => Err(PyIOError::new_err(err.to_string())),
            LanceError::Timeout { .. } => Err(PyTimeoutError::new_err(err.to_string())),
            root @ (LanceError::RetryableCommitConflict { .. }
            | LanceError::CommitConflict { .. }
            | LanceError::TooMuchWriteContention { .. }
            | LanceError::IncompatibleTransaction { .. }) => {
                let retryable = commit_conflict_retryable(root);
                Python::attach(|py| Err(commit_conflict_error(py, root, retryable)))
            }
            LanceError::Namespace { source, .. } => {
                // Try to downcast to NamespaceError and convert to proper Python exception
                if let Some(ns_err) = source.downcast_ref::<NamespaceError>() {
                    Python::attach(|py| Err(namespace_error_to_pyerr(py, ns_err)))
                } else {
                    log::warn!(
                        "Failed to downcast NamespaceError source, falling back to runtime error. \
                         This may indicate a version mismatch. Source type: {:?}",
                        source
                    );
                    Err(PyRuntimeError::new_err(err.to_string()))
                }
            }
            _ => Err(PyRuntimeError::new_err(err.to_string())),
        }
    }

    fn io_or_timeout_error(self) -> PyResult<T> {
        let Err(err) = &self else {
            return Ok(self.unwrap());
        };
        if let Some(py_err) = user_python_error(err) {
            return Err(py_err);
        }
        if let Some(version) = err.append_already_committed_version() {
            return Python::attach(|py| {
                let exception = PyModule::import(py, "lance.commit")?
                    .getattr("AppendAlreadyCommittedError")?
                    .call1((version,))?;
                Err(PyErr::from_value(exception))
            });
        }
        match err.find_root() {
            LanceError::Timeout { .. } => Err(PyTimeoutError::new_err(err.to_string())),
            root @ (LanceError::RetryableCommitConflict { .. }
            | LanceError::CommitConflict { .. }
            | LanceError::TooMuchWriteContention { .. }
            | LanceError::IncompatibleTransaction { .. }) => {
                let retryable = commit_conflict_retryable(root);
                Python::attach(|py| Err(commit_conflict_error(py, root, retryable)))
            }
            _ => Err(PyIOError::new_err(err.to_string())),
        }
    }

    fn io_or_commit_conflict_error(self) -> PyResult<T> {
        self.map_err(io_or_commit_conflict)
    }
}
