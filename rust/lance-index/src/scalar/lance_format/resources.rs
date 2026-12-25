// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, stream::BoxStream};
use lance_core::{
    Error, Result,
    cache::DeepSizeOf,
    utils::tokio::{MemoryOwned, with_cpu_work_owner},
};
use lance_file::{
    version::ConcreteFileVersion,
    writer::{EncodingResources, FileWriter, ResourceFileWriter},
};

use super::{IndexFile, IndexWriter, LanceIndexStore, WrittenMetadataSizes};
use crate::resources::{IndexBuildOutput, IndexBuildResources};

struct ResourceIndexWriter {
    path: String,
    inner: ResourceFileWriter,
    resources: Arc<IndexBuildResources>,
    output: Option<Arc<IndexBuildOutput>>,
    written_metadata_sizes: WrittenMetadataSizes,
    _state: Box<dyn Send + Sync>,
}

impl LanceIndexStore {
    pub(super) async fn create_file_with_resources(
        &self,
        name: &str,
        schema: Arc<Schema>,
        resources: Arc<IndexBuildResources>,
    ) -> Result<Box<dyn IndexWriter>> {
        let pool = resources.scratch_memory_pool();
        let state_bytes = name
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(|| Error::invalid_input("index output path state size overflow"))?;
        let state = pool.reserve("scalar index output state", state_bytes)?;
        let path = self.index_file_path(name)?;
        let output = resources.output_lifecycle(&lance_io::local::path_to_filesystem(&path)?)?;
        let schema_bytes = schema
            .fields()
            .iter()
            .try_fold(schema.metadata().deep_size_of(), |bytes, field| {
                bytes.checked_add(field.size())
            })
            .and_then(|bytes| bytes.checked_mul(16))
            .and_then(|bytes| bytes.checked_add(16384))
            .ok_or_else(|| Error::invalid_input("index output schema size overflow"))?;
        let _setup = pool.reserve("scalar output schema conversion", schema_bytes)?;
        let schema = schema.as_ref().try_into()?;
        let mut encoding = EncodingResources::new(resources.writer_resources());
        if resources.options().is_bounded() && resources.options().spill_limit_bytes != Some(0) {
            encoding = encoding.with_shared_page_metadata_spill(resources.spill_store().clone())?;
        }
        // Bounded scalar builds write canonical current segments. The
        // physical Lance file version is independent of the scalar index version.
        let inner = FileWriter::with_encoding_resources(
            &self.storage,
            &path,
            schema,
            ConcreteFileVersion::V2_2,
            encoding,
        )
        .await?;
        Ok(Box::new(ResourceIndexWriter {
            path: name.to_owned(),
            inner,
            resources,
            output,
            written_metadata_sizes: self.written_metadata_sizes.clone(),
            _state: state,
        }))
    }
}

#[async_trait]
impl IndexWriter for ResourceIndexWriter {
    async fn add_global_buffer_with_resources(
        &mut self,
        owner: Arc<dyn Send + Sync>,
        data: Bytes,
    ) -> Result<u32> {
        self.inner
            .add_global_buffer_with_resources(Bytes::from_owner(OwnedBytes {
                bytes: data,
                _owner: owner,
            }))
            .await
    }

    async fn add_global_buffer_stream_with_resources(
        &mut self,
        chunks: BoxStream<'static, Result<MemoryOwned<Bytes>>>,
    ) -> Result<u32> {
        self.inner
            .add_global_buffer_stream_with_resources(
                chunks
                    .map(|chunk| {
                        let (bytes, owner) = chunk?.into_parts();
                        Ok(Bytes::from_owner(OwnedBytes {
                            bytes,
                            _owner: Arc::new(owner),
                        }))
                    })
                    .boxed(),
            )
            .await
    }

    async fn write_record_batch(&mut self, _batch: RecordBatch) -> Result<u64> {
        Err(Error::invalid_input(
            "resource-aware index output requires an input owner",
        ))
    }

    async fn write_record_batch_with_resources(
        &mut self,
        owner: Arc<dyn Send + Sync>,
        batch: RecordBatch,
    ) -> Result<u64> {
        let offset = self.inner.tell().await?;
        with_cpu_work_owner(owner, self.inner.write_batch_with_resources(&batch)).await?;
        Ok(offset)
    }

    async fn finish(&mut self) -> Result<IndexFile> {
        let result = self
            .inner
            .finish_with_publication(|| {
                if let Some(output) = &self.output {
                    output.published();
                }
            })
            .await?;
        let size_bytes = result.summary().size_bytes;
        self.written_metadata_sizes
            .lock()
            .map_err(|_| Error::internal("index file metadata lock poisoned"))?
            .insert(
                self.path.clone(),
                Some((size_bytes, result.metadata_size_bytes())),
            );
        Ok(IndexFile {
            path: self.path.clone(),
            size_bytes,
        })
    }

    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        let bytes = metadata
            .deep_size_of()
            .checked_mul(16)
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(|| Error::invalid_input("index schema metadata size overflow"))?;
        let _metadata = self
            .resources
            .scratch_memory_pool()
            .reserve("scalar output schema metadata", bytes)?;
        self.inner.add_schema_metadata(metadata)?;
        self.finish().await
    }
}

struct OwnedBytes {
    bytes: Bytes,
    _owner: Arc<dyn Send + Sync>,
}

impl AsRef<[u8]> for OwnedBytes {
    fn as_ref(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}
