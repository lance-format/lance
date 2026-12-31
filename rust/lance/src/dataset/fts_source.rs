// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Snapshot-bound document lookup for full-text search.

use std::{collections::HashMap, future::Future, sync::Arc};

use arrow_array::{Array, RecordBatch, StringArray, cast::AsArray};
use arrow_schema::DataType;
use datafusion::{
    error::DataFusionError,
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
};
use futures::{TryStreamExt, future::BoxFuture, stream};
use lance_core::datatypes::FTS_SOURCE_KEY;
use lance_index::scalar::inverted::DocumentGranularity;

use super::{Dataset, SnapshotIdentity};
use crate::index::scalar::inverted::resolve_fts_field;
use crate::{Error, Result};

type Lookup =
    dyn Fn(StringArray) -> BoxFuture<'static, Result<HashMap<String, String>>> + Send + Sync;

// Keep unbound handles allocation-free and share bindings across scan clones.
// Binding another field copies only the map of handles.
pub(super) type FtsSources = HashMap<i32, Arc<FtsSource>>;

pub(super) struct FtsSource {
    snapshot: SnapshotIdentity,
    lookup: Box<Lookup>,
}

impl Dataset {
    /// Bind an external full-text document source to this exact revision.
    ///
    /// Declare a top-level Utf8 key field with Arrow metadata
    /// `lance:fts_source=key-v1` at table creation. Keys must be non-null
    /// and identify immutable text: if a document changes, change its key.
    /// Only tables with such fields require the external FTS reader and writer
    /// flags. Upgrade all clients before creating a marked table. MemWAL does
    /// not support full-text search on external documents.
    /// FTS on that field indexes the resolved documents. Filters, projections,
    /// and other index types continue to operate on the stored keys.
    ///
    /// The callback receives at most 2048 keys at a time (possibly repeated)
    /// and must return the text of every key from a consistent external snapshot.
    /// The caller is responsible for matching this snapshot to the dataset.
    /// Missing keys are errors, including during flat search of unindexed rows.
    /// Fully indexed search needs no callback. Total-hit metadata can still
    /// require the source when postings cannot establish a distinct count,
    /// for example after partitions are reordered or coverage overlaps.
    /// Rebind after a commit or reopen before training, updating, scanning
    /// uncovered rows or requesting counts that need this fallback.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::index::DatasetIndexExt;
    /// # use lance_index::{IndexType, scalar::InvertedIndexParams};
    /// # async fn build(mut ds: Dataset) -> Result<()> {
    /// let revision = ds.snapshot_identity().unwrap();
    /// ds = ds.with_fts_source("id", &revision, |keys| async move {
    ///     Ok(keys.iter().flatten().map(|k| (k.to_owned(), format!("document {k}"))).collect())
    /// })?;
    /// ds.create_index(&["id"], IndexType::Inverted, Some("documents".into()),
    ///                 &InvertedIndexParams::default(), true).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_fts_source<F, Fut>(
        mut self,
        column: &str,
        snapshot: &SnapshotIdentity,
        lookup: F,
    ) -> Result<Self>
    where
        F: Fn(StringArray) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<HashMap<String, String>>> + Send + 'static,
    {
        if self.snapshot_identity().as_ref() != Some(snapshot) {
            return Err(Error::invalid_input(
                "FTS source belongs to a different snapshot",
            ));
        }
        let field = resolve_fts_field(self.schema(), column, DocumentGranularity::Row)?;
        if !self.is_external_fts_field(field.final_field_id) {
            return Err(Error::invalid_input(format!(
                "FTS field '{column}' requires {FTS_SOURCE_KEY}=key-v1 at table creation"
            )));
        }
        Arc::make_mut(self.fts_sources.get_or_insert_default()).insert(
            field.final_field_id,
            Arc::new(FtsSource {
                snapshot: snapshot.clone(),
                lookup: Box::new(move |keys| Box::pin(lookup(keys))),
            }),
        );
        Ok(self)
    }

    pub(crate) fn is_external_fts_field(&self, id: i32) -> bool {
        self.schema()
            .field_by_id(id)
            .is_some_and(|field| field.metadata.contains_key(FTS_SOURCE_KEY))
    }

    /// Replace only the document input. Identities, deletion masks, ordering and
    /// fragment selection all come from Lance, never from the application.
    pub(crate) fn fts_documents(
        &self,
        id: i32,
        input: SendableRecordBatchStream,
        name: &str,
    ) -> Result<SendableRecordBatchStream> {
        if !self.is_external_fts_field(id) {
            return Ok(input);
        }
        let source = self.fts_sources.as_ref().and_then(|sources| sources.get(&id))
            .filter(|s| self.snapshot_identity().as_ref() == Some(&s.snapshot))
            .cloned()
            .ok_or_else(|| Error::invalid_input(format!(
                "missing FTS source for field {id} at version {}: bind with_fts_source to this snapshot",
                self.version_id()
            )))?;
        let schema = input.schema();
        let index = schema.index_of(name)?;
        if schema.field(index).data_type() != &DataType::Utf8 {
            return Err(Error::invalid_input(format!(
                "FTS key column '{name}' must be Utf8"
            )));
        }
        // The scan's byte budget measures keys, which can be much smaller
        // than the corresponding documents. Bound the lookup independently.
        const BATCH_ROWS: usize = 2048;
        let batches = input
            .map_ok(|batch| {
                stream::iter((0..batch.num_rows()).step_by(BATCH_ROWS).map(move |start| {
                    Ok(batch.slice(start, BATCH_ROWS.min(batch.num_rows() - start)))
                }))
            })
            .try_flatten()
            .and_then(move |batch| {
                let source = source.clone();
                async move {
                    source
                        .resolve(batch, index)
                        .await
                        .map_err(DataFusionError::from)
                }
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

impl FtsSource {
    async fn resolve(&self, batch: RecordBatch, index: usize) -> Result<RecordBatch> {
        let keys = batch.column(index).as_string::<i32>();
        if keys.null_count() != 0 {
            return Err(Error::invalid_input("external FTS keys must not be null"));
        }
        let documents = (self.lookup)(keys.clone()).await?;
        let mut bytes = 0usize;
        let values = keys
            .iter()
            .flatten()
            .map(|key| {
                let text = documents.get(key).ok_or_else(|| {
                    Error::invalid_input(format!("missing external FTS document for key '{key}'"))
                })?;
                bytes = bytes
                    .checked_add(text.len())
                    .filter(|n| *n <= i32::MAX as usize)
                    .ok_or_else(|| {
                        Error::invalid_input("external FTS batch exceeds Utf8 offset capacity")
                    })?;
                Ok(text.as_str())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut columns = batch.columns().to_vec();
        columns[index] = Arc::new(StringArray::from(values));
        Ok(RecordBatch::try_new(batch.schema(), columns)?)
    }
}
