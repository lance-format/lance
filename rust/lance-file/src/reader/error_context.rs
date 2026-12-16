// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatchIterator, RecordBatchReader};
use arrow_schema::ArrowError;
use futures::{StreamExt, stream::BoxStream};
use lance_arrow::RecordBatchExt;
use lance_core::Error;
use lance_encoding::decoder::{DecodeColumnError, ReadBatchTask};
use object_store::path::Path;

use super::CachedProjectionPlan;

#[derive(Debug)]
struct ReadFileError {
    path: Arc<Path>,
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

pub(super) fn with_file_context(path: &Arc<Path>, error: Error) -> Error {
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
        } if section != **path => Error::CorruptFile {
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
        other => other,
    }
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

#[cfg(test)]
pub(super) async fn check_decode_errors(
    reader: super::FileReader,
    path: &Path,
    stream_error: &Error,
) {
    let check = |error: &Error| {
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert_eq!(
            error.to_string().matches(path.as_ref()).count(),
            1,
            "{error}"
        );
    };
    check(stream_error);
    let mut tasks = reader
        .read_tasks(
            lance_io::ReadBatchParams::RangeFull,
            1024,
            None,
            super::FilterExpression::no_filter(),
        )
        .await
        .unwrap();
    check(&tasks.next().await.unwrap().task.await.unwrap_err());
    let error = tokio::task::spawn_blocking(move || {
        reader
            .read_stream_projected_blocking(
                lance_io::ReadBatchParams::RangeFull,
                1024,
                None,
                super::FilterExpression::no_filter(),
            )
            .unwrap()
            .next()
            .unwrap()
            .unwrap_err()
    })
    .await
    .unwrap();
    check(&Error::from(error));
}
