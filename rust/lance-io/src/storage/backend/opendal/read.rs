// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, stream};
use opendal::{BytesRange, options};

use super::errors::{from_error, unsupported};
use super::{OpendalBackend, key};
use crate::storage::backend::{resume_guard, unquote, verify_guard, verify_read};
use crate::storage::{
    Error, Metadata, Path, ReadGuard, ReadOptions, ReadResponse, ReadSpan, Result, StatOptions,
};

fn guards(
    guard: &Option<ReadGuard>,
    etag: bool,
    version: bool,
) -> Result<(Option<String>, Option<String>)> {
    match guard {
        Some(ReadGuard::IfMatch(value)) if etag => Ok((Some(value.clone()), None)),
        Some(ReadGuard::Version(value)) if version => Ok((None, Some(value.clone()))),
        None => Ok((None, None)),
        _ => Err(unsupported(format!(
            "unsupported OpenDAL read guard {guard:?}"
        ))),
    }
}

impl OpendalBackend {
    pub(super) fn metadata(&self, location: Path, meta: &opendal::Metadata) -> Metadata {
        let hf = matches!(self.reader.info().scheme(), "hf" | "huggingface");
        Metadata {
            location,
            size: meta.content_length(),
            last_modified: meta
                .last_modified()
                .and_then(|ts| {
                    let ts = ts.into_inner();
                    DateTime::<Utc>::from_timestamp(ts.as_second(), ts.subsec_nanosecond() as u32)
                })
                .unwrap_or_default(),
            // The HF tree API returns an unquoted OID, downloads an HTTP ETag.
            e_tag: meta
                .etag()
                .map(|v| if hf { unquote(v) } else { v }.to_owned()),
            version: meta.version().map(str::to_owned),
        }
    }

    pub(super) async fn stat_object(&self, path: &Path, opts: StatOptions) -> Result<Metadata> {
        let cap = self.reader.info().capability();
        let (if_match, version) =
            guards(&opts.guard, cap.stat_with_if_match, cap.stat_with_version)?;
        let metadata = self
            .reader
            .stat_options(
                &key(path)?,
                options::StatOptions {
                    if_match,
                    version,
                    ..Default::default()
                },
            )
            .await
            .map_err(|e| from_error(e, path))?;
        let meta = self.metadata(path.clone(), &metadata);
        verify_guard(&meta, &opts.guard)?;
        Ok(meta)
    }

    pub(super) async fn read_object(&self, path: &Path, opts: ReadOptions) -> Result<ReadResponse> {
        let operator = if opts.snapshot {
            &self.snapshot
        } else if opts.cacheable {
            self.cached_reader.as_ref().unwrap_or(&self.reader)
        } else {
            &self.reader
        };
        let cap = operator.info().capability();
        let (if_match, version) =
            guards(&opts.guard, cap.read_with_if_match, cap.read_with_version)?;
        let invalid = || Error::InvalidRange {
            path: path.to_string(),
            source: format!("invalid read span {:?}", opts.span).into(),
        };
        let requested = match &opts.span {
            ReadSpan::Full => BytesRange::default(),
            ReadSpan::Range(r) if r.is_empty() => return Err(invalid()),
            ReadSpan::Range(r) if r.end == u64::MAX => BytesRange::from(r.start..),
            ReadSpan::Range(r) => BytesRange::from(r.clone()),
            ReadSpan::Suffix(0) => return Err(invalid()),
            // SimulateLayer uses a separate stat to select the range. A
            // concurrent overwrite can make those offsets stale before GET.
            ReadSpan::Suffix(_) if !operator.base_service().capability_dyn().read_with_suffix => {
                return Err(unsupported(format!(
                    "{} does not support native suffix reads",
                    operator.info().scheme()
                )));
            }
            ReadSpan::Suffix(n) => BytesRange::suffix(*n),
        };
        let map_error = |e| from_error(e, path);
        let reader = operator
            .reader_options(
                &key(path)?,
                options::ReaderOptions {
                    if_match,
                    version,
                    ..Default::default()
                },
            )
            .await
            .map_err(map_error)?;
        // Memory rejects a bounded span crossing EOF before returning any
        // metadata. Slice its zero-copy tail locally in the same response.
        let local_slice =
            operator.info().scheme() == "memory" && matches!(opts.span, ReadSpan::Range(_));
        let request = if local_slice {
            BytesRange::from(requested.offset()..)
        } else {
            requested
        };
        let mut stream = reader.into_stream(request).await.map_err(map_error)?;
        let metadata = stream.metadata().await.map_err(map_error)?;
        let meta = self.metadata(path.clone(), &metadata);
        verify_read(&meta, &opts)?;
        let range = match &opts.span {
            ReadSpan::Full => 0..meta.size,
            ReadSpan::Range(r) if r.start >= meta.size => return Err(invalid()),
            ReadSpan::Range(r) => r.start..r.end.min(meta.size),
            ReadSpan::Suffix(n) => meta.size.saturating_sub(*n)..meta.size,
        };
        let resume = resume_guard(
            &meta,
            opts.guard,
            cap.read_with_if_match && cap.stat_with_if_match,
            cap.read_with_version && cap.stat_with_version,
        );
        // OpenDAL checks the requested length at EOF, even when Content-Range
        // shows a shorter object. Stop at the proven end of this response,
        // without reopening the key or suppressing an early body error.
        let clipped = requested
            .size()
            .is_some_and(|n| n > range.end - range.start);
        let remaining = range.end - range.start;
        let body = stream::try_unfold(
            (stream, remaining, path.clone()),
            move |(mut stream, remaining, path)| async move {
                if (local_slice || clipped) && remaining == 0 {
                    return Ok(None);
                }
                let Some(mut buffer) = stream.try_next().await.map_err(|e| from_error(e, &path))?
                else {
                    if remaining == 0 {
                        return Ok(None);
                    }
                    return Err(Error::Io {
                        status: None,
                        retryable: true,
                        source: format!("{path} ended {remaining} bytes early").into(),
                    });
                };
                if local_slice && buffer.len() as u64 > remaining {
                    buffer.truncate(remaining as usize);
                }
                let remaining =
                    remaining
                        .checked_sub(buffer.len() as u64)
                        .ok_or_else(|| Error::Io {
                            status: None,
                            retryable: false,
                            source: format!("{path} exceeded its advertised range").into(),
                        })?;
                Ok(Some((
                    stream::iter(Iterator::map(buffer, Ok)),
                    (stream, remaining, path),
                )))
            },
        )
        .try_flatten()
        .boxed();
        Ok(ReadResponse {
            meta,
            range,
            body,
            resume,
        })
    }
}
