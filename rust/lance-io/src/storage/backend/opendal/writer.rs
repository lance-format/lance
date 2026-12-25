// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use async_trait::async_trait;
use bytes::Bytes;
use opendal::{Buffer, Writer, options::WriteOptions};
use tokio::runtime::Handle;

use super::{
    OpendalBackend,
    errors::{from_error, publication, unsupported, write_error},
    key,
};
use crate::object_writer::{initial_upload_size, max_upload_parallelism, streaming_part_size};
use crate::storage::{Error, Path, Result, StorageWriter, WriteCondition, WritePayload};

impl OpendalBackend {
    fn write_options(&self, condition: &WriteCondition) -> Result<WriteOptions> {
        self.check_publication(condition)?;
        let info = self.publisher.info();
        if !info.capability().write {
            return Err(unsupported(format!(
                "{} does not support writes",
                info.scheme()
            )));
        }
        let mut opts = WriteOptions::default();
        match condition {
            WriteCondition::Overwrite => {}
            WriteCondition::Create => opts.if_not_exists = true,
            WriteCondition::IfMatch(tag) => opts.if_match = Some(tag.clone()),
            WriteCondition::IfVersion(id) => opts.if_version_match = Some(id.clone()),
        }
        Ok(opts)
    }

    pub(super) async fn write_payload(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> Result<Option<String>> {
        let payload = Buffer::from_iter(data.iter().cloned());
        // S3 checks the precondition at CompleteMultipartUpload. Keep the
        // handle through staging so cancellation can release the upload ID.
        if self.publisher.info().scheme() == "s3" && payload.len() > initial_upload_size() {
            let mut writer = self
                .open_writer(path, condition, Some(payload.len()))
                .await?;
            if let Err(error) = writer.active().write(payload).await {
                writer.cancel().await;
                return Err(write_error(error, path, writer.create));
            }
            return Box::new(writer).finish().await;
        }
        let options = self.write_options(&condition)?;
        let (operator, _) = self.publication_operator();
        operator
            .write_options(&key(path)?, payload, options)
            .await
            .map(|meta| meta.etag().map(str::to_owned))
            .map_err(|e| publication(e, path, condition == WriteCondition::Create))
    }

    pub(super) async fn open_writer(
        &self,
        path: &Path,
        condition: WriteCondition,
        size: Option<usize>,
    ) -> Result<OpendalWriter> {
        let mut options = self.write_options(&condition)?;
        options.concurrent = max_upload_parallelism();
        if options.concurrent == 0 {
            return Err(Error::InvalidInput {
                source: "LANCE_UPLOAD_CONCURRENCY must be greater than zero".into(),
            });
        }
        let scheme = self.publisher.info().scheme();
        let max_parts = match scheme {
            "s3" | "oss" | "cos" | "tos" => Some(10_000),
            // Conditional GCS writes use resumable sessions, not XML multipart.
            "gcs" if condition == WriteCondition::Overwrite => Some(10_000),
            "azblob" => {
                // Azure allows 4,000 MiB per block, below the S3 upper bound
                // accepted by LANCE_INITIAL_UPLOAD_SIZE.
                if initial_upload_size() > 4_000 * 1024 * 1024 {
                    return Err(Error::InvalidInput {
                        source: format!("LANCE_INITIAL_UPLOAD_SIZE={} exceeds the Azure Blob block limit of 4000 MiB", initial_upload_size()).into(),
                    });
                }
                Some(50_000)
            }
            _ => None,
        };
        // An explicit OpenDAL chunk splits every write into exact-size
        // parts. Leave it unset when Lance assembles the streaming parts.
        let parts = max_parts
            .filter(|_| size.is_none())
            .map(|limit| StreamingParts {
                limit,
                constant: self.constant_parts,
                ..Default::default()
            });
        if parts.is_none() {
            options.chunk =
                Some(initial_upload_size().max(size.unwrap_or_default().div_ceil(10_000)));
        }
        let (operator, publishing) = self.publication_operator();
        let writer = operator
            .writer_options(&key(path)?, options)
            .await
            .map_err(|e| write_error(e, path, condition == WriteCondition::Create))?;
        Ok(OpendalWriter {
            writer: Some(writer),
            parts,
            interrupted: false,
            path: path.clone(),
            create: condition == WriteCondition::Create,
            runtime: Handle::try_current().ok(),
            closing: false,
            publishing,
        })
    }
}

#[derive(Default)]
struct StreamingParts {
    limit: usize,
    constant: bool,
    pending: Vec<Bytes>,
    buffered: usize,
    submitted: usize,
}

impl StreamingParts {
    fn push(&mut self, data: &mut Bytes) -> Result<Option<Buffer>> {
        if self.submitted == self.limit {
            return Err(Error::InvalidInput {
                source: format!("upload exceeds the service limit of {} parts", self.limit).into(),
            });
        }
        let size = if self.constant {
            initial_upload_size()
        } else {
            streaming_part_size(self.submitted / 100)
        };
        let n = (size - self.buffered).min(data.len());
        self.pending.push(data.split_to(n));
        self.buffered += n;
        if self.buffered < size {
            return Ok(None);
        }
        self.buffered = 0;
        self.submitted += 1;
        Ok(Some(Buffer::from_iter(std::mem::take(&mut self.pending))))
    }
}

pub(super) struct OpendalWriter {
    writer: Option<Writer>,
    parts: Option<StreamingParts>,
    interrupted: bool,
    path: Path,
    create: bool,
    runtime: Option<Handle>,
    closing: bool,
    publishing: Option<Arc<AtomicBool>>,
}

impl fmt::Debug for OpendalWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpendalWriter")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl OpendalWriter {
    fn active(&mut self) -> &mut Writer {
        self.writer.as_mut().expect("upload is active")
    }

    fn can_abort(&self) -> bool {
        // S3 can prove close is still staging parts. Otherwise close itself
        // is the point from which publication can no longer be ruled out.
        if let Some(flag) = &self.publishing {
            return !flag.load(Ordering::Acquire);
        }
        !self.closing
    }

    fn abort_task(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        if !self.can_abort() {
            return None;
        }
        let mut writer = self.writer.take()?;
        Some(self.runtime.as_ref()?.spawn(async move {
            if let Err(error) = writer.abort().await {
                log::warn!("Failed to abort staged OpenDAL upload: {error}");
            }
        }))
    }

    async fn cancel(&mut self) {
        if let Some(task) = self.abort_task() {
            let _ = task.await;
        }
    }
}

impl Drop for OpendalWriter {
    fn drop(&mut self) {
        self.abort_task();
    }
}

#[async_trait]
impl StorageWriter for OpendalWriter {
    async fn write(&mut self, mut data: Bytes) -> Result<()> {
        if self.interrupted {
            return Err(Error::InvalidInput {
                source: "upload was interrupted".into(),
            });
        }
        // Cancellation can leave a prefix staged. Never publish that prefix.
        self.interrupted = true;
        while !data.is_empty() {
            let chunk = if let Some(parts) = &mut self.parts {
                let Some(chunk) = parts.push(&mut data)? else {
                    break;
                };
                chunk
            } else {
                Buffer::from(std::mem::take(&mut data))
            };
            self.active()
                .write(chunk)
                .await
                .map_err(|e| write_error(e, &self.path, self.create))?;
        }
        self.interrupted = false;
        Ok(())
    }

    async fn finish(mut self: Box<Self>) -> Result<Option<String>> {
        if self.interrupted {
            self.cancel().await;
            return Err(Error::InvalidInput {
                source: "upload was interrupted".into(),
            });
        }
        if let Some(parts) = self.parts.take()
            && parts.buffered > 0
            && let Err(error) = self.active().write(Buffer::from_iter(parts.pending)).await
        {
            self.cancel().await;
            return Err(write_error(error, &self.path, self.create));
        }
        self.closing = true;
        match self.active().close().await {
            Ok(meta) => {
                self.writer.take();
                Ok(meta.etag().map(str::to_owned))
            }
            Err(error) if self.can_abort() => {
                self.cancel().await;
                Err(write_error(error, &self.path, self.create))
            }
            Err(error) => Err(publication(error, &self.path, self.create)),
        }
    }

    async fn abort(mut self: Box<Self>) -> Result<()> {
        let result = self.active().abort().await;
        self.writer.take();
        result.map_err(|e| from_error(e, &self.path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_writer::{INITIAL_UPLOAD_STEP, upload_memory_bound_bytes};

    #[test]
    fn adaptive_parts_cover_five_tib() {
        let mut parts = StreamingParts {
            limit: 10_000,
            ..Default::default()
        };
        let chunk = Bytes::from(vec![0; INITIAL_UPLOAD_STEP]);
        let total = 52_u64 << 30;
        let mut remaining = total;
        let mut uploaded = 0;
        let mut largest = 0;
        while remaining > 0 {
            let len = remaining.min(chunk.len() as u64);
            remaining -= len;
            let mut bytes = chunk.slice(..len as usize);
            while !bytes.is_empty() {
                if let Some(part) = parts.push(&mut bytes).unwrap() {
                    uploaded += part.len() as u64;
                    largest = largest.max(part.len() as u64);
                }
            }
        }
        assert!(parts.submitted < 2_000);
        assert_eq!(uploaded + parts.buffered as u64, total);
        assert_eq!(
            upload_memory_bound_bytes(total, false),
            largest * (max_upload_parallelism() as u64 + 2)
        );
        let capacity: u64 = (0..parts.limit / 100)
            .map(|tier| 100 * streaming_part_size(tier) as u64)
            .sum();
        assert!(capacity >= 5 << 40);
    }
}
