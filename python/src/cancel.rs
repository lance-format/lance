// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Context-scoped cancellation of blocking Lance calls.
//!
//! Every blocking call from Python goes through [`crate::executor::BackgroundExecutor`]
//! (`spawn` / `block_on`), which already polls every 100ms for a pending
//! `KeyboardInterrupt`. Python delivers signals to the main thread only, so a
//! call running on a worker thread (a web server's thread pool) could never be
//! stopped. A [`PyCancelToken`] fills that gap: `with token:` binds it to the
//! current Python context, the executor captures the context's tokens when a
//! call starts and checks them on the same 100ms tick, and `token.cancel()` from
//! any thread makes the call drop its future (aborting the spawned task) and
//! raise `QueryCancelledError`. Dropping the future is what stops the work below:
//! scans abort their I/O and decode tasks on drop.
//!
//! Bindings use `contextvars`, so asyncio tasks and `asyncio.to_thread` inherit
//! them while raw new threads do not. Without a bound token, the only added work
//! is one empty `ContextVar` lookup when a blocking call starts.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

pyo3::create_exception!(
    lance,
    QueryCancelledError,
    PyRuntimeError,
    "A blocking Lance call was stopped because its CancelToken was cancelled."
);

// A tuple of PyCancelToken objects, innermost last. ContextVars propagate to
// asyncio tasks and worker threads without sharing mutations between contexts.
static ACTIVE: OnceLock<Py<PyAny>> = OnceLock::new();

pub fn init(py: Python<'_>) -> PyResult<()> {
    if ACTIVE.get().is_none() {
        let active = py
            .import("contextvars")?
            .getattr("ContextVar")?
            .call1(("lance_cancel_tokens",))?;
        let _ = ACTIVE.set(active.unbind());
    }
    Ok(())
}

fn active_tokens(py: Python<'_>) -> PyResult<Vec<Py<PyCancelToken>>> {
    ACTIVE
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("cancel module is not initialized"))?
        .call_method1(py, "get", (PyTuple::empty(py),))?
        .extract(py)
}

fn set_active_tokens(py: Python<'_>, tokens: Vec<Py<PyCancelToken>>) -> PyResult<()> {
    ACTIVE
        .get()
        .ok_or_else(|| PyRuntimeError::new_err("cancel module is not initialized"))?
        .call_method1(py, "set", (PyTuple::new(py, tokens)?,))?;
    Ok(())
}

#[derive(Default)]
pub struct CancelState {
    cancelled: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl CancelState {
    /// Cancel; returns false when it was already cancelled (first reason wins).
    fn cancel(&self, reason: Option<String>) -> bool {
        let mut slot = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if self.cancelled.load(Ordering::Acquire) {
            return false;
        }
        *slot = reason;
        self.cancelled.store(true, Ordering::Release);
        true
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn reason(&self) -> Option<String> {
        self.reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// The tokens bound to a Python context, captured when a blocking call starts.
#[derive(Clone, Default)]
pub struct CancelScope(Vec<Arc<CancelState>>);

impl CancelScope {
    /// Tokens in the current context (empty without an attached interpreter).
    pub fn current() -> PyResult<Self> {
        if ACTIVE.get().is_none() {
            return Ok(Self::default());
        }
        Python::try_attach(|py| {
            let states = active_tokens(py)?
                .into_iter()
                .map(|token| token.get().state.clone())
                .collect();
            Ok(Self(states))
        })
        .unwrap_or_else(|| Ok(Self::default()))
    }

    /// `Err(QueryCancelledError)` once any captured token is cancelled.
    pub fn check(&self) -> PyResult<()> {
        for state in &self.0 {
            if state.is_cancelled() {
                let reason = state.reason().unwrap_or_else(|| "cancelled".to_string());
                return Err(QueryCancelledError::new_err(format!(
                    "lance query cancelled: {reason}"
                )));
            }
        }
        Ok(())
    }
}

/// Cancels the blocking Lance calls made in the Python contexts it is bound to.
///
/// ```python
/// token = lance.CancelToken()
/// with token:                     # binds the token to this context
///     ds.to_table(...)            # raises QueryCancelledError once cancelled
/// token.cancel("deadline")        # from any thread
/// ```
///
/// A cancelled call stops within about 100ms; work already running on Lance's
/// CPU pool finishes its current unit (a batch or a partition) and is dropped.
/// Bindings follow `contextvars`: asyncio tasks and `asyncio.to_thread` inherit
/// them, while raw new threads do not. Keep the token bound while consuming a
/// reader; readers surface cancellation as an Arrow error containing the
/// cancellation reason.
///
/// Meant for reads: cancelling a write can leave unreferenced data files
/// behind, and a write that reports cancellation may already have committed.
#[pyclass(name = "CancelToken", module = "lance", frozen)]
pub struct PyCancelToken {
    state: Arc<CancelState>,
}

#[pymethods]
impl PyCancelToken {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(CancelState::default()),
        }
    }

    /// Cancel every call bound to this token. Returns False if already cancelled.
    #[pyo3(signature = (reason = None))]
    fn cancel(&self, reason: Option<String>) -> bool {
        self.state.cancel(reason)
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.state.is_cancelled()
    }

    #[getter]
    fn reason(&self) -> Option<String> {
        self.state.reason()
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        let py = slf.py();
        let token = Py::from(slf);
        let mut tokens = active_tokens(py)?;
        tokens.push(token.clone_ref(py));
        set_active_tokens(py, tokens)?;
        Ok(token)
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<bool> {
        let mut tokens = active_tokens(py)?;
        if let Some(pos) = tokens
            .iter()
            .rposition(|token| Arc::ptr_eq(&token.get().state, &self.state))
        {
            tokens.remove(pos);
            set_active_tokens(py, tokens)?;
        }
        Ok(false)
    }

    fn __repr__(&self) -> String {
        match (self.state.is_cancelled(), self.state.reason()) {
            (false, _) => "CancelToken(active)".to_string(),
            (true, Some(reason)) => format!("CancelToken(cancelled: {reason})"),
            (true, None) => "CancelToken(cancelled)".to_string(),
        }
    }
}

/// Number of tokens bound to the current Python context (for tests).
#[pyfunction]
pub fn _bound_cancel_tokens(py: Python<'_>) -> PyResult<usize> {
    Ok(active_tokens(py)?.len())
}

#[cfg(test)]
impl CancelState {
    pub(crate) fn cancel_for_test(&self, reason: Option<String>) -> bool {
        self.cancel(reason)
    }

    pub(crate) fn is_cancelled_for_test(&self) -> bool {
        self.is_cancelled()
    }

    pub(crate) fn reason_for_test(&self) -> Option<String> {
        self.reason()
    }
}

#[cfg(test)]
impl CancelScope {
    pub(crate) fn from_state_for_test(state: Arc<CancelState>) -> Self {
        Self(vec![state])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_scope_never_cancels() {
        assert!(CancelScope::current().unwrap().0.is_empty());
        assert!(CancelScope::default().check().is_ok());
    }

    #[test]
    fn first_reason_wins() {
        let state = CancelState::default();
        assert!(state.cancel(Some("deadline".into())));
        assert!(!state.cancel(Some("disconnect".into())));
        assert_eq!(state.reason().as_deref(), Some("deadline"));
    }

    #[test]
    fn scope_sees_cancel_from_another_thread() {
        let state = Arc::new(CancelState::default());
        let scope = CancelScope(vec![state.clone()]);
        assert!(scope.check().is_ok());
        std::thread::spawn(move || state.cancel(None))
            .join()
            .unwrap();
        assert!(scope.0[0].is_cancelled());
    }
}
