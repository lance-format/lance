// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::RecordBatch;
use bytes::Bytes;
use futures::{Stream, TryStreamExt, pin_mut};
use lance_core::{
    Error, Result,
    datatypes::{Field, Schema},
    utils::tokio::{cpu_work_owner, with_cpu_work_owner},
};
use lance_encoding::encoder::{bounded_array_workspace, validate_bounded_field};
use lance_io::{
    object_writer::StagedLocalOutput,
    spill::{SpillResources, SpillStore},
    storage::{Path, Storage},
};

use crate::{version::ConcreteFileVersion, versions};

use super::{FileWriteResult, FileWriteSummary, FileWriter, FileWriterOptions};

tokio::task_local! {
    pub(super) static DEFERRED_BATCH_RESERVATION: Arc<dyn Send + Sync>;
}

/// Supplies the shared memory and dispatch owner for a bounded file write.
#[derive(Clone)]
pub struct EncodingResources {
    owner: Arc<dyn SpillResources>,
    scratch: Option<Arc<dyn SpillStore>>,
}

impl EncodingResources {
    /// Use the owning operation's fallible reservation and dispatch adapter.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_file::writer::EncodingResources;
    /// # use lance_io::spill::SpillResources;
    /// fn configure(owner: Arc<dyn SpillResources>) -> EncodingResources {
    ///     EncodingResources::new(owner)
    /// }
    /// ```
    pub fn new(owner: Arc<dyn SpillResources>) -> Self {
        Self {
            owner,
            scratch: None,
        }
    }

    /// Spill page metadata into the operation's existing scratch scope. The
    /// scratch scope must have been configured with this same resource owner.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_file::writer::EncodingResources;
    /// # use lance_io::spill::SpillStore;
    /// fn configure(resources: EncodingResources, scratch: Arc<dyn SpillStore>)
    ///     -> lance_core::Result<EncodingResources> {
    ///     resources.with_shared_page_metadata_spill(scratch)
    /// }
    /// ```
    pub fn with_shared_page_metadata_spill(mut self, scratch: Arc<dyn SpillStore>) -> Result<Self> {
        if !scratch.uses_resources(&self.owner) {
            return Err(Error::invalid_input(
                "page metadata spill must use the file writer's resource owner",
            ));
        }
        self.scratch = Some(scratch);
        Ok(self)
    }
}

/// A v2.2 or v2.3 writer that admits each batch before encoding and publishes
/// staged local output only after successful finalization.
///
/// The bounded profile supports primitive, binary, string, list, struct and
/// primitive fixed-size-list fields using built-in raw value codecs. It flushes
/// each batch's arrays at a page boundary. Deferred batches hold their
/// allowance through the in-order page write. Page and file metadata remain
/// charged until finalization. A failed or cancelled operation abandons the
/// writer, including its unpublished output.
pub struct ResourceFileWriter {
    active: Option<ActiveWriter>,
}

struct ActiveWriter {
    writer: FileWriter,
    output: StagedLocalOutput,
    schema_lease: Arc<dyn Send + Sync>,
    owner: Arc<dyn SpillResources>,
}

fn schema_workspace_overflow() -> Error {
    Error::invalid_input("writer schema allowance overflow")
}

fn metadata_workspace(metadata: &HashMap<String, String>) -> Result<usize> {
    // Include spare buckets and control bytes. Some schema copies retain the
    // input map's allocation even when most entries have been removed.
    let buckets = metadata
        .capacity()
        .checked_mul(128)
        .ok_or_else(schema_workspace_overflow)?;
    metadata.iter().try_fold(buckets, |bytes, (key, value)| {
        bytes
            .checked_add(key.capacity())
            .and_then(|bytes| bytes.checked_add(value.capacity()))
            .ok_or_else(schema_workspace_overflow)
    })
}

fn field_workspace(field: &Field, root_metadata: usize) -> Result<usize> {
    let field_metadata = metadata_workspace(&field.metadata)?;
    let retained_children = field
        .children
        .capacity()
        .checked_mul(size_of::<Field>())
        .ok_or_else(schema_workspace_overflow)?;
    // The Lance schema, encoder fields, expected Arrow fields, protobuf
    // fields and descriptor serialization can overlap. Their trees each
    // contain one copy per node. Encoders also own copies of root metadata.
    let bytes = field
        .name
        .capacity()
        .checked_add(field.logical_type.as_str().len())
        .and_then(|size| size.checked_add(field_metadata))
        .and_then(|size| size.checked_mul(16))
        .and_then(|size| size.checked_add(4096))
        .and_then(|size| size.checked_add(root_metadata))
        .and_then(|size| size.checked_add(retained_children))
        .ok_or_else(schema_workspace_overflow)?;
    field.children.iter().try_fold(bytes, |bytes, child| {
        bytes
            .checked_add(field_workspace(child, root_metadata)?)
            .ok_or_else(schema_workspace_overflow)
    })
}

fn schema_workspace(schema: &Schema) -> Result<usize> {
    let roots = schema
        .fields
        .capacity()
        .checked_mul(size_of::<Field>())
        .ok_or_else(schema_workspace_overflow)?;
    let bytes = metadata_workspace(&schema.metadata)?
        .checked_mul(16)
        .and_then(|bytes| bytes.checked_add(16 * 1024))
        .and_then(|bytes| bytes.checked_add(roots))
        .ok_or_else(schema_workspace_overflow)?;
    schema.fields.iter().try_fold(bytes, |bytes, root| {
        let root_metadata = metadata_workspace(&root.metadata)?;
        bytes
            .checked_add(field_workspace(root, root_metadata)?)
            .ok_or_else(schema_workspace_overflow)
    })
}

impl FileWriter {
    /// Create a charged writer for a new native local file.
    ///
    /// ```no_run
    /// # use lance_core::{datatypes::Schema, Result};
    /// # use lance_file::{version::ConcreteFileVersion, writer::{EncodingResources, FileWriter}};
    /// # use lance_io::storage::{Path, Storage};
    /// # async fn example(storage: &Storage, path: &Path, schema: Schema, resources: EncodingResources) -> Result<()> {
    /// let mut writer = FileWriter::with_encoding_resources(
    ///     storage, path, schema, ConcreteFileVersion::V2_2, resources,
    /// ).await?;
    /// writer.finish().await?;
    /// # Ok(()) }
    /// ```
    pub async fn with_encoding_resources(
        storage: &Storage,
        path: &Path,
        schema: Schema,
        version: ConcreteFileVersion,
        resources: EncodingResources,
    ) -> Result<ResourceFileWriter> {
        if !matches!(
            version,
            ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
        ) {
            return Err(Error::not_supported(format!(
                "resource-aware file output for {version:?}"
            )));
        }
        let EncodingResources { owner, scratch } = resources;
        owner.check_open("initialize resource-aware file writer")?;
        let schema_bytes = schema_workspace(&schema)?;
        let schema_lease = owner.reserve("file schema and finalization", schema_bytes)?;
        for field in &schema.fields {
            validate_bounded_field(field)?;
        }
        let (object_writer, output) = storage
            .create_staged_with_resources(path, owner.clone())
            .await?;
        let options = FileWriterOptions {
            data_cache_bytes: Some(0),
            keep_original_array: Some(true),
            max_page_bytes: Some(u64::MAX),
        };
        let writer = match version {
            ConcreteFileVersion::V2_2 => versions::v2_2::Writer::try_new_with_resources(
                object_writer,
                schema,
                options,
                owner.clone(),
                scratch,
            )?
            .into(),
            ConcreteFileVersion::V2_3 => versions::v2_3::Writer::try_new_with_resources(
                object_writer,
                schema,
                options,
                owner.clone(),
                scratch,
            )?
            .into(),
            _ => {
                return Err(Error::internal(
                    "unsupported version passed writer validation",
                ));
            }
        };
        Ok(ResourceFileWriter {
            active: Some(ActiveWriter {
                writer,
                output,
                schema_lease: Arc::from(schema_lease),
                owner,
            }),
        })
    }
}

impl ResourceFileWriter {
    /// Return the current file offset.
    #[doc(hidden)]
    pub async fn tell(&mut self) -> Result<u64> {
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| Error::io("resource-aware file writer is no longer usable"))?;
        active.writer.tell().await
    }

    /// Attach schema metadata admitted by the caller through finalization.
    #[doc(hidden)]
    pub fn add_schema_metadata(&mut self, metadata: HashMap<String, String>) -> Result<()> {
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| Error::io("resource-aware file writer is no longer usable"))?;
        for (key, value) in metadata {
            active.writer.add_schema_metadata(key, value);
        }
        Ok(())
    }

    fn take(&mut self) -> Result<ActiveWriter> {
        self.active
            .take()
            .ok_or_else(|| Error::io("resource-aware file writer is no longer usable"))
    }

    /// Admit and write one batch, flushing its page encoders before return.
    ///
    /// ```
    /// # use arrow_array::RecordBatch;
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter, batch: &RecordBatch) -> lance_core::Result<()> {
    /// writer.write_batch_with_resources(batch).await
    /// # }
    /// ```
    pub async fn write_batch_with_resources(&mut self, batch: &RecordBatch) -> Result<()> {
        self.write_batch_inner(batch, None).await
    }

    /// Start a charged batch encode and queue its pages for in-order writing.
    ///
    /// The batch allowance stays live until the output pages have been written.
    /// The shared pool may refuse admission before the batch limit is reached.
    ///
    /// ```
    /// # use arrow_array::RecordBatch;
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter, batch: &RecordBatch) -> lance_core::Result<()> {
    /// writer.write_batch_deferred_with_resources(batch, 1).await?;
    /// writer.write_pending().await
    /// # }
    /// ```
    pub async fn write_batch_deferred_with_resources(
        &mut self,
        batch: &RecordBatch,
        max_pending: usize,
    ) -> Result<()> {
        self.write_batch_inner(batch, Some(max_pending)).await
    }

    async fn write_batch_inner(
        &mut self,
        batch: &RecordBatch,
        max_pending: Option<usize>,
    ) -> Result<()> {
        let mut state = self.take()?;
        let stage = "encode file batch";
        state.owner.check_open(stage)?;
        let bytes = batch.columns().iter().try_fold(4096usize, |bytes, array| {
            bytes
                .checked_add(bounded_array_workspace(array.as_ref())?)
                .ok_or_else(|| Error::invalid_input("file batch encoding allowance overflow"))
        })?;
        let lease = state.owner.reserve(stage, bytes)?;
        let job = state.owner.start_io(stage)?;
        let workspace: Arc<dyn Send + Sync> = Arc::new((lease, state.schema_lease.clone()));
        let work_owner = Arc::new((workspace.clone(), job, cpu_work_owner()));
        with_cpu_work_owner(work_owner, async {
            match max_pending {
                Some(max_pending) => {
                    DEFERRED_BATCH_RESERVATION
                        .scope(
                            workspace,
                            state.writer.write_batch_deferred(batch, max_pending),
                        )
                        .await
                }
                None => state.writer.write_batch(batch).await,
            }
        })
        .await?;
        self.active = Some(state);
        Ok(())
    }

    /// Write every deferred batch and release its encoding allowance.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<()> {
    /// writer.write_pending().await
    /// # }
    /// ```
    pub async fn write_pending(&mut self) -> Result<()> {
        let mut state = self.take()?;
        state.owner.check_open("write pending encoded pages")?;
        state.writer.write_pending().await?;
        self.active = Some(state);
        Ok(())
    }

    /// Append a global buffer using the native writer's admitted copy.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<u32> {
    /// writer.add_global_buffer_with_resources(bytes::Bytes::from_static(b"index")).await
    /// # }
    /// ```
    pub async fn add_global_buffer_with_resources(&mut self, buffer: Bytes) -> Result<u32> {
        let mut state = self.take()?;
        state.owner.check_open("append global buffer")?;
        let index = state.writer.add_global_buffer(buffer).await?;
        self.active = Some(state);
        Ok(index)
    }

    /// Append chunks to one global buffer without concatenating them in memory.
    /// The caller owns any memory held by the input stream.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<u32> {
    /// let chunks = futures::stream::iter([Ok(bytes::Bytes::from_static(b"index"))]);
    /// writer.add_global_buffer_stream_with_resources(chunks).await
    /// # }
    /// ```
    pub async fn add_global_buffer_stream_with_resources(
        &mut self,
        chunks: impl Stream<Item = Result<Bytes>>,
    ) -> Result<u32> {
        let mut state = self.take()?;
        state.owner.check_open("append streamed global buffer")?;
        state.writer.begin_global_buffer_stream().await?;
        pin_mut!(chunks);
        while let Some(bytes) = chunks.try_next().await? {
            state.writer.write_global_buffer_chunk(&bytes).await?;
        }
        let index = state.writer.finish_global_buffer_stream().await?;
        self.active = Some(state);
        Ok(index)
    }

    /// Seal and publish the file without replacing an existing destination.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<()> {
    /// let summary = writer.finish().await?;
    /// assert!(summary.size_bytes > 0);
    /// # Ok(()) }
    /// ```
    pub async fn finish(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_with_metadata_size().await?.summary())
    }

    /// Seal and publish the file, returning its exact metadata suffix size.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<()> {
    /// let size = writer.finish_with_metadata_size().await?.metadata_size_bytes();
    /// assert!(size.get() >= 40);
    /// # Ok(()) }
    /// ```
    pub async fn finish_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        self.finish_with_publication(|| {}).await
    }

    /// Finalize the file and acknowledge successful create-only publication.
    ///
    /// The callback runs synchronously after the destination is created and
    /// any requested durability sync succeeds. A cancelled or failed finish
    /// leaves the callback uncalled.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// # async fn example(writer: &mut ResourceFileWriter) -> lance_core::Result<()> {
    /// let mut published = false;
    /// writer.finish_with_publication(|| published = true).await?;
    /// assert!(published);
    /// # Ok(()) }
    /// ```
    pub async fn finish_with_publication(
        &mut self,
        on_publish: impl FnOnce(),
    ) -> Result<FileWriteResult> {
        let ActiveWriter {
            mut writer,
            output,
            schema_lease,
            owner,
        } = self.take()?;
        let stage = "finalize resource-aware file";
        owner.check_open(stage)?;
        let job = owner.start_io(stage)?;
        let result = with_cpu_work_owner(
            Arc::new((schema_lease.clone(), job)),
            writer.finish_with_metadata_size(),
        )
        .await?;
        drop(writer);
        output.publish()?;
        on_publish();
        Ok(result)
    }

    /// Abandon this writer and release its staged file when outstanding work ends.
    ///
    /// ```
    /// # use lance_file::writer::ResourceFileWriter;
    /// fn discard(writer: &mut ResourceFileWriter) {
    ///     writer.abort();
    /// }
    /// ```
    pub fn abort(&mut self) {
        self.active = None;
    }
}
