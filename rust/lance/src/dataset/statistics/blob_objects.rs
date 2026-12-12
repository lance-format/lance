// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use arrow_array::{
    Array, RecordBatch,
    builder::{ArrayBuilder, StringBuilder, UInt32Builder, UInt64Builder},
    cast::AsArray,
    types::{UInt32Type, UInt64Type},
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use datafusion::{functions_aggregate::expr_fn::max, prelude::col};
use futures::{StreamExt, TryStreamExt, future::ready, stream::FuturesUnordered};
use lance_core::{
    Error, Result,
    datatypes::{BlobHandling, Field as LanceField, FieldId, Projection},
};
use lance_datafusion::exec::{LanceExecutionOptions, SessionContextExt, new_session_context};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table_runtime::blob::{
    blob_leaf_paths,
    locate::{BlobLocator, StoredBlob, join_base_and_relative_path},
    stored_blob_rows,
};
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use crate::Dataset;

impl Dataset {
    /// Count the full lengths of distinct Lance-owned Blob v2 objects referenced
    /// by live rows of this snapshot, including unused space in a shared object.
    /// Inline values, external objects, and objects reachable only from other
    /// versions are excluded. An empty Managed reference may have no backing object.
    ///
    /// The scan reads descriptors, can spill object keys to disk, and requests
    /// each object's length once. An object is identified by its resolved store
    /// client and full path. Independently configured clients are counted separately.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn report(dataset: &Dataset) -> Result<()> {
    /// let bytes = dataset.referenced_blob_object_bytes().await?;
    /// # Ok(()) }
    /// ```
    pub async fn referenced_blob_object_bytes(&self) -> Result<u64> {
        let leaves = blob_leaf_paths(self.schema());
        if leaves.is_empty() {
            return Ok(0);
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("base", DataType::UInt32, true),
            Field::new("path", DataType::Utf8, false),
            Field::new("required_end", DataType::UInt64, true),
        ]));
        let (tx, rx) = mpsc::channel(1);
        let input = RecordBatchStreamAdapter::new(schema.clone(), ReceiverStream::new(rx));
        let context = new_session_context(&LanceExecutionOptions {
            use_spilling: true,
            target_partition: Some(1),
            ..Default::default()
        });
        let objects = context
            .read_one_shot(Box::pin(input))?
            .aggregate(
                vec![col("base"), col("path")],
                vec![max(col("required_end")).alias("required_end")],
            )?
            .execute_stream()
            .await?;

        let produce = self.send_blob_object_keys(&leaves, schema, tx);
        let measure = measure_objects(self, objects);
        let (_, bytes) = futures::try_join!(produce, measure)?;
        Ok(bytes)
    }

    async fn send_blob_object_keys(
        &self,
        leaves: &[(FieldId, Vec<&LanceField>)],
        schema: SchemaRef,
        tx: mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        let projection = Projection::empty(Arc::new(self.clone()))
            .union_predicate(LanceField::is_blob_v2)
            .to_bare_schema();
        let mut scan = self.scan();
        scan.project_with_schema(&projection)?
            .blob_handling(BlobHandling::AllDescriptions)
            .with_row_address();
        let mut descriptors = scan.try_into_stream().await?;
        let view = self.table_view();

        let mut keys = ObjectKeys::new(schema);
        // Several base IDs can resolve to one client. Keep one representative
        // base for the length lookup and use full paths across overlapping roots.
        let mut bases = HashMap::new();
        let mut clients = HashMap::new();
        while let Some(batch) = descriptors.try_next().await? {
            for (field_id, ancestry) in leaves {
                // The locator caches data-file paths for each visited fragment.
                // Retain them only while consuming this descriptor batch.
                let mut locator = BlobLocator::new(view, *field_id);
                for row in stored_blob_rows(&batch, ancestry)? {
                    let (addr, blob) = row?;
                    let (base, relative, required_end) = match blob {
                        StoredBlob::Managed {
                            base_id,
                            uri,
                            position,
                            size,
                        } => (
                            locator.managed_base(base_id, addr).await?,
                            Cow::Borrowed(uri),
                            (size != 0).then_some(position + size),
                        ),
                        StoredBlob::Packed {
                            blob_id,
                            position,
                            size,
                        } => {
                            let (base, path) = locator.sidecar(addr, blob_id).await?;
                            (base, Cow::Owned(path.to_string()), Some(position + size))
                        }
                        StoredBlob::Dedicated { blob_id, size } => {
                            let (base, path) = locator.sidecar(addr, blob_id).await?;
                            (base, Cow::Owned(path.to_string()), Some(size))
                        }
                        StoredBlob::Inline { .. }
                        | StoredBlob::Empty
                        | StoredBlob::External { .. } => continue,
                    };
                    let (representative, root) = match bases.entry(base) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let store = self.storage(base).await?;
                            let representative =
                                *clients.entry(Arc::as_ptr(&store) as usize).or_insert(base);
                            entry.insert((representative, self.table_view().blob_base_path(base)?))
                        }
                    };
                    let path = join_base_and_relative_path(root, &relative)?;
                    keys.bases.append_option(*representative);
                    keys.paths.append_value(path.as_ref());
                    keys.ends.append_option(required_end);
                    // Also cap nested list expansion within a single source row.
                    if keys.paths.len() >= 1024 || keys.paths.values_slice().len() >= 1024 * 1024 {
                        keys.send(&tx).await?;
                    }
                }
            }
        }
        if !keys.paths.is_empty() {
            keys.send(&tx).await?;
        }
        Ok(())
    }
}

async fn measure_objects(dataset: &Dataset, mut groups: SendableRecordBatchStream) -> Result<u64> {
    let parallelism = dataset.table_state.storage.io_parallelism();
    let mut clients = HashMap::new();
    let mut pending = FuturesUnordered::new();
    let mut total = 0;
    let add = |bytes: u64, size| {
        bytes
            .checked_add(size)
            .ok_or_else(|| Error::invalid_input("Referenced Blob object bytes overflow u64"))
    };
    while let Some(batch) = groups.try_next().await? {
        let bases = batch.column(0).as_primitive::<UInt32Type>();
        let paths = batch.column(1).as_string::<i32>();
        let ends = batch.column(2).as_primitive::<UInt64Type>();
        for row in 0..batch.num_rows() {
            let base = bases.is_valid(row).then(|| bases.value(row));
            let (store, permits) = match clients.entry(base) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let store = dataset.storage(base).await?;
                    let permits = Arc::new(Semaphore::new(store.io_parallelism()));
                    entry.insert((store, permits))
                }
            };
            let path = Path::parse(paths.value(row))
                .map_err(|err| Error::internal(format!("Invalid grouped Blob path: {err}")))?;
            let end = ends.is_valid(row).then(|| ends.value(row));
            pending.push(measure_object(store.clone(), permits.clone(), path, end));
            if pending.len() >= parallelism {
                total = add(total, pending.select_next_some().await?)?;
            }
        }
    }
    pending
        .try_fold(total, |bytes, size| ready(add(bytes, size)))
        .await
}

async fn measure_object(
    store: Arc<Storage>,
    permits: Arc<Semaphore>,
    path: Path,
    required_end: Option<u64>,
) -> Result<u64> {
    let _permit = permits
        .acquire()
        .await
        .map_err(|_| Error::internal("Blob size request limiter closed"))?;
    let size = match store.size(&path).await {
        Ok(size) => size,
        Err(lance_io::storage::Error::NotFound { .. }) if required_end.is_none() => return Ok(0),
        Err(err) => return Err(err.into()),
    };
    if let Some(end) = required_end
        && end > size
    {
        return Err(Error::corrupt_file(
            path,
            format!("Blob range ends at {end} beyond the object's {size} bytes"),
        ));
    }
    Ok(size)
}

struct ObjectKeys {
    schema: SchemaRef,
    bases: UInt32Builder,
    paths: StringBuilder,
    ends: UInt64Builder,
}

impl ObjectKeys {
    fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            bases: UInt32Builder::new(),
            paths: StringBuilder::new(),
            ends: UInt64Builder::new(),
        }
    }

    async fn send(
        &mut self,
        tx: &mpsc::Sender<datafusion::common::Result<RecordBatch>>,
    ) -> Result<()> {
        let batch = RecordBatch::try_new(
            self.schema.clone(),
            vec![
                Arc::new(self.bases.finish()),
                Arc::new(self.paths.finish()),
                Arc::new(self.ends.finish()),
            ],
        )?;
        tx.send(Ok(batch))
            .await
            .map_err(|_| Error::internal("Blob object aggregation stopped consuming descriptors"))
    }
}
