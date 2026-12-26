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

use std::sync::mpsc::RecvTimeoutError;

use futures::Future;
use pyo3::{PyErr, PyResult, Python, exceptions::PyRuntimeError, ffi};
use tokio::sync::Notify;

use crate::cancel::CancelScope;

pub const SIGNAL_CHECK_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// Run `f` attached to the interpreter, for a caller that has no `Python` token.
/// `f` gets `None` when the interpreter is not available.
///
/// PyO3 looks up whether a thread is attached in its own counter, which misses a
/// release by other native code. PyArrow releases the GIL before it reads the next
/// batch of a Lance stream. When Lance itself called that Python code, the counter
/// still says "attached", and `Python::try_attach` alone would use the interpreter
/// without the GIL. `PyGILState_Ensure` asks CPython, and nests if the GIL is held.
fn attach_current<R>(f: impl FnOnce(Option<Python<'_>>) -> R) -> R {
    struct GilState(ffi::PyGILState_STATE);

    impl Drop for GilState {
        fn drop(&mut self) {
            // SAFETY: `self.0` comes from `PyGILState_Ensure` on this thread, and
            // everything attached after it was released before this drop.
            unsafe { ffi::PyGILState_Release(self.0) }
        }
    }

    // A thread without a Python state is not attached, and PyO3's counter knows that.
    // Leave it to `try_attach`, which can also see that the interpreter is shutting down.
    // SAFETY: the interpreter is initialized.
    let _gil = unsafe {
        (ffi::Py_IsInitialized() != 0 && !ffi::PyGILState_GetThisThreadState().is_null())
            .then(|| GilState(ffi::PyGILState_Ensure()))
    };
    let mut f = Some(f);
    if let Some(result) = Python::try_attach(|py| {
        let f = f.take().expect("f should not be taken");
        f(Some(py))
    }) {
        return result;
    }
    let f = f.take().expect("f should still be available");
    f(None)
}

/// Format an error for a stream consumer that may not hold the GIL.
pub fn error_message(error: PyErr) -> String {
    attach_current(move |py| match py {
        Some(_) => error.to_string(),
        None => "interrupted while the Python interpreter was not available".to_string(),
    })
}

/// Call Python code from a Lance task.
///
/// The code can call back into Lance, which blocks this thread. Tokio must first
/// hand the other tasks of this worker to another thread. Only a multi-thread
/// runtime can do that.
pub fn attach_callback<R>(f: impl FnOnce(Python<'_>) -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| Python::attach(f))
        }
        _ => Python::attach(f),
    }
}

/// A wrapper around tokio runtime.
///
/// This is used to spawn tasks in the background and wait synchronously for them
/// to complete. This is important for cases where we want to avoid nested
/// block_on() calls.
///
/// The methods also make sure that the GIL is released before spawning the task.
pub struct BackgroundExecutor {
    pub runtime: tokio::runtime::Runtime,
}

impl BackgroundExecutor {
    pub fn get_runtime_handle(&self) -> Option<tokio::runtime::Handle> {
        Some(self.runtime.handle().clone())
    }
    /// Creates a tokio runtime and spawns a thread to run it.
    pub fn new() -> Self {
        // Create a new Runtime to run tasks
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("lance_background_thread")
            .build()
            .expect("Creating Tokio runtime");

        Self { runtime }
    }

    /// Spawn a task and wait for it to complete.
    ///
    /// This method is safe to use with inputs that may reference a Rust async
    /// runtime.
    pub fn spawn<T>(&self, py: Option<Python<'_>>, task: T) -> PyResult<T::Output>
    where
        T: Future + Send + 'static,
        T::Output: Send + 'static,
    {
        if let Some(py) = py {
            py.detach(|| self.spawn_impl(task))
        } else {
            attach_current(|py| match py {
                Some(py) => py.detach(|| self.spawn_impl(task)),
                None => self.spawn_impl(task),
            })
        }
    }

    fn spawn_impl<T>(&self, task: T) -> PyResult<T::Output>
    where
        T: Future + Send + 'static,
        T::Output: Send + 'static,
    {
        // Capture tokens from the calling Python context.
        let cancel = CancelScope::current()?;
        cancel.check()?;

        let (tx, rx) = std::sync::mpsc::channel::<T::Output>();

        let fut = Box::pin(async move {
            let task_output = task.await;
            tokio::task::spawn_blocking(move || {
                tx.send(task_output).ok();
            })
            .await
            .unwrap();
        });

        let handle = self.runtime.spawn(fut);

        loop {
            // Check for keyboard interrupts
            let signal_check = match Python::try_attach(|py| py.check_signals()) {
                Some(result) => result,
                // Python may be finalizing or unavailable. In this state we can't
                // observe KeyboardInterrupt reliably, but we should not panic.
                None => Ok(()),
            };
            match signal_check {
                Ok(_) => {}
                Err(err) => {
                    handle.abort();
                    return Err(err);
                }
            }
            if let Err(err) = cancel.check() {
                // A result that is already there wins over the cancel.
                if let Ok(output) = rx.try_recv() {
                    return Ok(output);
                }
                handle.abort();
                return Err(err);
            }
            // Wait for 100ms before checking signals again
            match rx.recv_timeout(SIGNAL_CHECK_INTERVAL) {
                Ok(output) => return Ok(output),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    handle.abort();
                    return Err(PyRuntimeError::new_err("Task was aborted"));
                }
            }
        }
    }

    /// Spawn a task in the background
    pub fn spawn_background<T>(&self, py: Option<Python<'_>>, task: T)
    where
        T: Future + Send + 'static,
        T::Output: Send + 'static,
    {
        if let Some(py) = py {
            py.detach(|| {
                self.runtime.spawn(task);
            })
        } else {
            attach_current(|py| match py {
                Some(py) => py.detach(|| {
                    self.runtime.spawn(task);
                }),
                None => {
                    self.runtime.spawn(task);
                }
            })
        }
    }

    /// Block on a future and wait for it to complete.
    ///
    /// This helper method also frees the GIL before blocking.
    ///
    /// This method is NOT safe to use with inputs that may reference a Rust async
    /// runtime. If the future references an async runtime, it will panic on an
    /// error: "Cannot start a runtime from within a runtime."
    pub fn block_on<F: Future + Send>(
        &self,
        py: Option<Python<'_>>,
        future: F,
    ) -> PyResult<F::Output>
    where
        F::Output: Send,
    {
        let run = |py: Option<Python<'_>>| {
            // Capture tokens from the calling Python context.
            let cancel = CancelScope::current()?;
            cancel.check()?;
            let future = Self::result_or_interrupt(future, cancel);
            match py {
                Some(py) => py.detach(|| self.runtime.block_on(future)),
                None => self.runtime.block_on(future),
            }
        };
        if py.is_some() {
            run(py)
        } else {
            attach_current(run)
        }
    }

    /// Block on a future, draining a caller-provided pump whenever `wake` is
    /// notified and at least every `SIGNAL_CHECK_INTERVAL`.
    ///
    /// This is intended for progress callbacks where the future emits events from
    /// background tasks and the caller needs to run Python code while waiting for
    /// the future to complete. A producer that waits for its event to be pumped
    /// notifies `wake` so that it does not wait for the next interval.
    ///
    /// A pump error while the future runs is returned and the future is dropped
    /// unfinished. The pump runs once more after the future completes, so events
    /// queued during the final poll are still delivered; an error from that final
    /// drain is logged and the future's own output is returned.
    ///
    /// Unlike [`block_on`], this method does **not** wrap the future in
    /// `result_or_interrupt`, so keyboard interrupts are only checked on the
    /// main thread between poll intervals (`SIGNAL_CHECK_INTERVAL`).  This is
    /// acceptable because index operations yield frequently to emit progress
    /// events.
    pub fn block_on_pumping<F, P>(
        &self,
        py: Option<Python<'_>>,
        future: F,
        wake: &Notify,
        mut pump: P,
    ) -> PyResult<F::Output>
    where
        F: Future + Send,
        F::Output: Send,
        P: FnMut() -> PyResult<()>,
    {
        let mut future = std::pin::pin!(future);
        // Capture tokens from the calling Python context.
        let cancel = CancelScope::current()?;

        loop {
            pump()?;

            let signal_check = match Python::try_attach(|py| py.check_signals()) {
                Some(result) => result,
                None => Ok(()),
            };
            signal_check?;
            cancel.check()?;

            let maybe_output = if let Some(py) = py {
                py.detach(|| {
                    self.runtime.block_on(async {
                        tokio::select! {
                            result = &mut future => Some(result),
                            _ = wake.notified() => None,
                            _ = tokio::time::sleep(SIGNAL_CHECK_INTERVAL) => None,
                        }
                    })
                })
            } else if let Some(result) = Python::try_attach(|py| {
                py.detach(|| {
                    self.runtime.block_on(async {
                        tokio::select! {
                            result = &mut future => Some(result),
                            _ = wake.notified() => None,
                            _ = tokio::time::sleep(SIGNAL_CHECK_INTERVAL) => None,
                        }
                    })
                })
            }) {
                result
            } else {
                self.runtime.block_on(async {
                    tokio::select! {
                        result = &mut future => Some(result),
                        _ = wake.notified() => None,
                        _ = tokio::time::sleep(SIGNAL_CHECK_INTERVAL) => None,
                    }
                })
            };

            if let Some(output) = maybe_output {
                // Producers that must not continue past a rejected event wait
                // for it to be pumped, so whatever is left here only reports
                // work that already finished. Whether the operation succeeded
                // must not depend on how late such an event was drained.
                if let Err(err) = pump() {
                    log::warn!(
                        "Ignoring progress callback error after the index operation finished: {}",
                        err
                    );
                }
                return Ok(output);
            }
        }
    }

    async fn result_or_interrupt<F>(future: F, cancel: CancelScope) -> PyResult<F::Output>
    where
        F: Future + Send,
        F::Output: Send,
    {
        let interrupt_future = async {
            loop {
                // Check for keyboard interrupts
                let signal_check = match Python::try_attach(|py| py.check_signals()) {
                    Some(result) => result,
                    // Python may be finalizing or unavailable. In this state we can't
                    // observe KeyboardInterrupt reliably, but we should not panic.
                    None => Ok(()),
                };
                match signal_check {
                    Ok(_) => {
                        // A cancelled token ends the call like an interrupt: the
                        // select below drops `future`, which aborts its work.
                        cancel.check()?;
                        // Wait for 100ms before checking signals again
                        tokio::time::sleep(SIGNAL_CHECK_INTERVAL).await;
                    }
                    Err(err) => return Err(err),
                }
            }
        };

        tokio::select! {
            result = future => Ok(result),
            err = interrupt_future => err,
        }
    }

    /// Spawn a Rust future on this fork-safe Tokio runtime and return an
    /// `asyncio.Future` that resolves with its converted Python value.
    ///
    /// - Reuses Lance's existing `BackgroundExecutor` runtime (no second
    ///   Tokio runtime and no external `pyo3-async-runtimes` dependency).
    /// - Uses `Python::try_attach` when completing the future so interpreter
    ///   shutdown cannot trigger a `PyGILState_Release` crash.
    /// - Registers a done callback that aborts the Tokio task if the returned
    ///   `asyncio.Future` is cancelled.
    pub fn future_into_py<'py, F, T, C>(
        &self,
        py: Python<'py>,
        future: F,
        convert: C,
    ) -> PyResult<pyo3::Bound<'py, pyo3::PyAny>>
    where
        F: Future<Output = PyResult<T>> + Send + 'static,
        T: Send + 'static,
        C: FnOnce(Python<'_>, T) -> PyResult<pyo3::Py<pyo3::PyAny>> + Send + 'static,
    {
        use pyo3::prelude::*;

        let asyncio = py.import("asyncio")?;
        let event_loop = asyncio.call_method0("get_running_loop")?;
        let py_future = event_loop.call_method0("create_future")?;
        let loop_ref = event_loop.unbind();
        let fut_ref = py_future.clone().unbind();

        let task = self.runtime.spawn(async move {
            let outcome = future.await;
            Python::try_attach(|py| {
                let loop_bound = loop_ref.bind(py);
                let fut_bound = fut_ref.bind(py);
                if matches!(
                    fut_bound.call_method0("cancelled").and_then(|v| v.extract::<bool>()),
                    Ok(true)
                ) {
                    return;
                }
                match outcome.and_then(|val| convert(py, val)) {
                    Ok(py_val) => {
                        let _ = loop_bound.call_method1(
                            "call_soon_threadsafe",
                            (fut_bound.getattr("set_result").unwrap(), py_val),
                        );
                    }
                    Err(err) => {
                        let _ = loop_bound.call_method1(
                            "call_soon_threadsafe",
                            (fut_bound.getattr("set_exception").unwrap(), err.into_value(py)),
                        );
                    }
                }
            });
        });

        let callback = Py::new(
            py,
            AbortOnCancel {
                handle: task.abort_handle(),
            },
        )?;
        py_future.call_method1("add_done_callback", (callback,))?;
        Ok(py_future)
    }
}

#[pyo3::pyclass(module = "lance._lib")]
struct AbortOnCancel {
    handle: tokio::task::AbortHandle,
}

#[pyo3::pymethods]
impl AbortOnCancel {
    fn __call__(&self, fut: &pyo3::Bound<'_, pyo3::PyAny>) {
        use pyo3::prelude::*;
        if matches!(
            fut.call_method0("cancelled").and_then(|v| v.extract::<bool>()),
            Ok(true)
        ) {
            self.handle.abort();
        }
    }
}

impl Default for BackgroundExecutor {
    fn default() -> Self {
        Self::new()
    }
}
