// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::conversions::{at_path, publication};
use crate::object_writer::{
    INITIAL_UPLOAD_STEP, MAX_UPLOAD_PART_SIZE, initial_upload_size, max_upload_parallelism,
};
use crate::storage::{Error, Path, Result, StorageWriter};
use async_trait::async_trait;
use bytes::Bytes;
use tokio::task::JoinSet;

#[derive(Debug)]
pub(super) struct ObjectStoreWriter {
    path: Path,
    upload: Option<Box<dyn ::object_store::MultipartUpload>>,
    runtime: Option<tokio::runtime::Handle>,
    tasks: JoinSet<::object_store::Result<()>>,
    pending: Vec<Bytes>,
    buffered: usize,
    parts: usize,
    constant: bool,
    parallelism: usize,
    failed: bool,
}

fn effective_upload_parallelism(
    configured: usize,
    explicit_env: bool,
    memory_limit: Option<u64>,
    part_bytes: usize,
) -> Result<std::num::NonZeroUsize> {
    let configured =
        std::num::NonZeroUsize::new(configured).ok_or_else(|| Error::InvalidInput {
            source: "LANCE_UPLOAD_CONCURRENCY must be greater than zero, got 0".into(),
        })?;
    if explicit_env {
        return Ok(configured);
    }
    let Some(limit) = lance_core::memory::constrained_cgroup_limit_bytes(memory_limit) else {
        return Ok(configured);
    };
    // Under constrained Linux cgroups (< 2 GiB), keep a single writer's
    // staging + in-flight multipart buffers within ~1/16 of the container
    // limit (2 in-flight parts = 15 MiB total at 256 MiB with 5 MiB parts,
    // down from 10 in-flight = 55 MiB). >= 2 GiB pods and uncapped hosts
    // keep full upload parallelism.
    let total_parts = (limit / 16) / (part_bytes.max(1) as u64);
    let in_flight = total_parts.saturating_sub(1).max(1) as usize;
    Ok(configured.min(std::num::NonZeroUsize::new(in_flight).unwrap()))
}

impl ObjectStoreWriter {
    pub(super) fn parallelism() -> Result<std::num::NonZeroUsize> {
        effective_upload_parallelism(
            max_upload_parallelism(),
            std::env::var_os("LANCE_UPLOAD_CONCURRENCY").is_some(),
            lance_core::memory::cgroup_memory_limit_bytes(),
            initial_upload_size(),
        )
    }

    pub(super) fn new(
        path: Path,
        upload: Box<dyn ::object_store::MultipartUpload>,
        constant: bool,
        parallelism: std::num::NonZeroUsize,
    ) -> Self {
        Self {
            path,
            upload: Some(upload),
            runtime: tokio::runtime::Handle::try_current().ok(),
            tasks: JoinSet::new(),
            pending: Vec::new(),
            buffered: 0,
            parts: 0,
            constant,
            parallelism: parallelism.get(),
            failed: false,
        }
    }

    fn part_size(&self) -> usize {
        if self.constant {
            initial_upload_size()
        } else {
            (self.parts / 100 + 1)
                .saturating_mul(INITIAL_UPLOAD_STEP)
                .clamp(initial_upload_size(), MAX_UPLOAD_PART_SIZE)
        }
    }

    async fn drain_to(&mut self, remaining: usize) -> Result<()> {
        while self.tasks.len() > remaining {
            if let Some(result) = self.tasks.join_next().await {
                result
                    .map_err(|source| Error::Io {
                        status: None,
                        retryable: false,
                        source: Box::new(source),
                    })?
                    .map_err(|error| at_path(error, self.path.as_ref()))?;
            }
        }
        Ok(())
    }

    async fn submit(&mut self) -> Result<()> {
        self.drain_to(self.parallelism - 1).await?;
        let payload = std::mem::take(&mut self.pending).into_iter().collect();
        self.tasks.spawn(
            self.upload
                .as_mut()
                .expect("upload is active")
                .put_part(payload),
        );
        self.parts += 1;
        self.buffered = 0;
        Ok(())
    }

    async fn flush_parts(&mut self) -> Result<()> {
        if self.failed {
            return Err(Error::InvalidInput {
                source: "upload was interrupted".into(),
            });
        }
        if self.buffered != 0 || self.parts == 0 {
            self.submit().await?;
        }
        self.drain_to(0).await
    }
}

#[async_trait]
impl StorageWriter for ObjectStoreWriter {
    async fn write(&mut self, mut data: Bytes) -> Result<()> {
        if self.failed {
            return Err(Error::InvalidInput {
                source: "upload was interrupted".into(),
            });
        }
        // A cancelled write may already have handed a prefix to the SDK.
        self.failed = true;
        while !data.is_empty() {
            let size = self.part_size();
            let n = (size - self.buffered).min(data.len());
            self.pending.push(data.split_to(n));
            self.buffered += n;
            if self.buffered == size {
                self.submit().await?;
            }
        }
        self.failed = false;
        Ok(())
    }

    async fn finish(mut self: Box<Self>) -> Result<Option<String>> {
        if let Err(error) = self.flush_parts().await {
            if let Err(abort_error) = self.abort().await {
                log::warn!("Aborting failed upload: {abort_error}");
            }
            return Err(error);
        }
        // Once completion is sent an error can mean its acknowledgement was lost.
        self.upload
            .take()
            .expect("upload is active")
            .complete()
            .await
            .map(|r| r.e_tag)
            .map_err(|e| publication(e, &self.path))
    }

    async fn abort(mut self: Box<Self>) -> Result<()> {
        self.tasks.shutdown().await;
        self.upload
            .take()
            .expect("upload is active")
            .abort()
            .await
            .map_err(|e| at_path(e, self.path.as_ref()))
    }
}

impl Drop for ObjectStoreWriter {
    fn drop(&mut self) {
        // Cancellation while staging must release the multipart upload. Once
        // completion starts, the server may already have published the object.
        if let (Some(handle), Some(mut upload)) = (&self.runtime, self.upload.take()) {
            let mut tasks = std::mem::take(&mut self.tasks);
            handle.spawn(async move {
                tasks.shutdown().await;
                if let Err(error) = upload.abort().await {
                    log::warn!("Failed to abort cancelled upload: {error}");
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::object_store::{MultipartUpload, PutPayload, PutResult, UploadPart};
    use std::sync::Arc;
    use tokio::sync::Semaphore;

    #[test]
    fn test_effective_upload_parallelism_respects_cgroup_and_env_override() {
        let mib = 1024 * 1024;
        let part = 5 * mib as usize;
        // Constrained cgroups (< 2 GiB) bound in-flight multipart upload buffers.
        assert_eq!(
            effective_upload_parallelism(10, false, Some(256 * mib), part)
                .unwrap()
                .get(),
            2
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(512 * mib), part)
                .unwrap()
                .get(),
            5
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(64 * mib), part)
                .unwrap()
                .get(),
            1
        );
        // >= 2 GiB production pods and uncapped hosts keep full parallelism.
        assert_eq!(
            effective_upload_parallelism(10, false, Some(2048 * mib), part)
                .unwrap()
                .get(),
            10
        );
        assert_eq!(
            effective_upload_parallelism(10, false, Some(4096 * mib), part)
                .unwrap()
                .get(),
            10
        );
        assert_eq!(
            effective_upload_parallelism(10, false, None, part)
                .unwrap()
                .get(),
            10
        );
        // Explicit LANCE_UPLOAD_CONCURRENCY override and zero-validation stay untouched.
        assert_eq!(
            effective_upload_parallelism(10, true, Some(256 * mib), part)
                .unwrap()
                .get(),
            10
        );
        let error = effective_upload_parallelism(0, false, Some(256 * mib), part).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("LANCE_UPLOAD_CONCURRENCY"));
        assert!(error.to_string().contains("got 0"));
    }

    #[derive(Debug)]
    struct GatedUpload {
        started: Arc<Semaphore>,
        release: Arc<Semaphore>,
        completing: Arc<Semaphore>,
        aborted: Arc<Semaphore>,
    }

    #[async_trait]
    impl MultipartUpload for GatedUpload {
        fn put_part(&mut self, _: PutPayload) -> UploadPart {
            let started = self.started.clone();
            let release = self.release.clone();
            Box::pin(async move {
                started.add_permits(1);
                release.acquire().await.unwrap().forget();
                Ok(())
            })
        }
        async fn complete(&mut self) -> ::object_store::Result<PutResult> {
            self.completing.add_permits(1);
            std::future::pending().await
        }
        async fn abort(&mut self) -> ::object_store::Result<()> {
            self.aborted.add_permits(1);
            Ok(())
        }
    }

    #[rstest::rstest]
    #[case::one_part_at_a_time(1, false)]
    #[case::concurrent_parts(2, false)]
    #[case::during_completion(2, true)]
    #[tokio::test]
    async fn backpressure_and_cancellation(#[case] parallelism: usize, #[case] complete: bool) {
        let started = Arc::new(Semaphore::new(0));
        let release = Arc::new(Semaphore::new(0));
        let completing = Arc::new(Semaphore::new(0));
        let aborted = Arc::new(Semaphore::new(0));
        let upload = GatedUpload {
            started: started.clone(),
            release: release.clone(),
            completing: completing.clone(),
            aborted: aborted.clone(),
        };
        let mut writer = Box::new(ObjectStoreWriter::new(
            Path::from("gated"),
            Box::new(upload),
            true,
            parallelism.try_into().unwrap(),
        ));
        let part = Bytes::from(vec![1; initial_upload_size()]);
        for _ in 0..parallelism {
            writer.write(part.clone()).await.unwrap();
        }
        started
            .acquire_many(parallelism as u32)
            .await
            .unwrap()
            .forget();
        let mut write = Box::pin(writer.write(part));
        assert!(futures::poll!(&mut write).is_pending());
        assert_eq!(started.available_permits(), 0);
        if complete {
            release.add_permits(parallelism + 1);
            write.await.unwrap();
            let mut finish = writer.finish();
            tokio::select! {
                _ = completing.acquire() => {},
                result = &mut finish => panic!("unexpected finish: {result:?}")
            }
            drop(finish);
        } else {
            drop(write);
            drop(writer);
        }
        if complete {
            tokio::task::yield_now().await;
            assert_eq!(aborted.available_permits(), 0);
        } else {
            tokio::time::timeout(std::time::Duration::from_secs(1), aborted.acquire())
                .await
                .unwrap()
                .unwrap()
                .forget();
        }
    }
}
