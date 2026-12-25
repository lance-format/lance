// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatchIterator, RecordBatchReader};
use arrow_schema::ArrowError;
use futures::{StreamExt, stream::BoxStream};
use lance_arrow::RecordBatchExt;
use lance_core::{Error, error::CorruptFileSnafu};
use lance_encoding::decoder::{DecodeColumnError, ReadBatchTask};
use lance_io::scheduler::FileScheduler;
use lance_io::storage::Path;
use snafu::IntoError as _;

use super::CachedProjectionPlan;

#[derive(Debug)]
struct ReadFileError {
    path: Path,
    source: Box<dyn std::error::Error + Send + Sync>,
}

impl std::fmt::Display for ReadFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "failed to read file '{}': {}", self.path, self.source)
    }
}

impl std::error::Error for ReadFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

pub fn with_file_context(path: &Path, error: Error) -> Error {
    let context = |source| {
        Box::new(ReadFileError {
            path: path.clone(),
            source,
        })
    };
    match error {
        // The decoder uses the path field for the section name. Keep both it
        // and the variant that callers use to identify corruption.
        Error::CorruptFile {
            path: section,
            source,
            location,
            backtrace,
        } if section != path.as_ref() && !source.is::<ReadFileError>() => Error::CorruptFile {
            path: section,
            source: context(source),
            location,
            backtrace,
        },
        Error::Wrapped {
            error,
            location,
            backtrace,
        } if error.is::<DecodeColumnError>() => Error::Wrapped {
            error: context(error),
            location,
            backtrace,
        },
        // Concurrent requests receive one failure behind an `Arc`. While other
        // requests still hold it, the inner error cannot be moved, so rebuild
        // the same variant around it.
        Error::Shared { source: shared } => match Arc::try_unwrap(shared) {
            Ok(error) => with_file_context(path, error),
            Err(shared) => match shared.find_root() {
                Error::CorruptFile {
                    path: section,
                    source,
                    ..
                } if section != path.as_ref() && !source.is::<ReadFileError>() => {
                    let section = section.clone();
                    CorruptFileSnafu { path: section }
                        .into_error(context(Box::new(SharedCause(shared))))
                }
                Error::Wrapped { error, .. } if error.is::<DecodeColumnError>() => {
                    Error::wrapped(context(Box::new(SharedCause(shared))))
                }
                _ => Error::Shared { source: shared },
            },
        },
        other => other,
    }
}

/// Stands in for the boxed cause of a shared [`Error::CorruptFile`] or
/// [`Error::Wrapped`] root, with the same message. Its source is the shared
/// error itself, so callers can still reach the original typed error.
#[derive(Debug)]
struct SharedCause(Arc<Error>);

impl std::fmt::Display for SharedCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.find_root() {
            Error::CorruptFile { source, .. } => source.fmt(f),
            Error::Wrapped { error, .. } => error.fmt(f),
            other => other.fmt(f),
        }
    }
}

impl std::error::Error for SharedCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

/// Adds the scheduler's file path to errors from the file's metadata reads.
pub fn file_context(scheduler: &FileScheduler) -> impl Fn(Error) -> Error + Copy + '_ {
    move |error| with_file_context(scheduler.reader().path(), error)
}

pub(super) fn map_tasks(
    tasks: BoxStream<'static, ReadBatchTask>,
    plan: &CachedProjectionPlan,
    path: Arc<Path>,
) -> BoxStream<'static, ReadBatchTask> {
    let output = plan.output_schema.clone();
    tasks
        .map(move |task| {
            let output = output.clone();
            let path = path.clone();
            ReadBatchTask {
                num_rows: task.num_rows,
                task: Box::pin(async move {
                    let batch = task.task.await.map_err(|e| with_file_context(&path, e))?;
                    match output {
                        Some(output) => Ok(batch.project_by_schema(&output)?),
                        None => Ok(batch),
                    }
                }),
            }
        })
        .boxed()
}

pub(super) fn map_blocking(
    reader: Box<dyn RecordBatchReader + Send>,
    plan: &CachedProjectionPlan,
    path: Arc<Path>,
) -> Box<dyn RecordBatchReader + Send> {
    let output = plan.output_schema.clone();
    Box::new(RecordBatchIterator::new(
        reader.map(move |batch| {
            let batch = batch.map_err(|error| match error {
                ArrowError::ExternalError(source) => match source.downcast::<Error>() {
                    Ok(error) => ArrowError::from(with_file_context(&path, *error)),
                    Err(source) => ArrowError::ExternalError(source),
                },
                other => other,
            })?;
            match &output {
                Some(output) => batch.project_by_schema(output),
                None => Ok(batch),
            }
        }),
        plan.arrow_schema.clone(),
    ))
}
