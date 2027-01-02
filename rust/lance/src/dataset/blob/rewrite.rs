// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use lance_core::{Result, datatypes::Schema};
use lance_table_runtime::blob::BlobV2BatchRewritePlan as RuntimeRewritePlan;

use crate::Dataset;

pub use lance_table_runtime::blob::field_contains_blob_v2;

/// Used by compaction to preserve payload references or materialize payload bytes.
pub struct BlobV2BatchRewritePlan(RuntimeRewritePlan);

impl std::fmt::Debug for BlobV2BatchRewritePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BlobV2BatchRewritePlan")
            .finish_non_exhaustive()
    }
}

impl BlobV2BatchRewritePlan {
    /// Build a plan from the dataset schema and scanned batch schema.
    ///
    /// Input must include `_rowaddr`. Structs containing Blob v2 fields must
    /// include all children. Children are matched by name and retain their input order.
    /// Scan legacy blobs as binary and Blob v2 as descriptors.
    /// `keep_row_addr` retains `_rowaddr` in the output.
    ///
    /// `preserve_managed` keeps payload references instead of materializing bytes.
    /// It requires Managed blobs and a V2_2+ writer. Write output to the same
    /// dataset's primary storage.
    pub fn try_new(
        schema: &Schema,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
        preserve_managed: bool,
    ) -> Result<Self> {
        RuntimeRewritePlan::try_new(schema, input_schema, keep_row_addr, preserve_managed).map(Self)
    }

    /// Build a plan whose output another dataset can be written from.
    ///
    /// The input is as for [`Self::try_new`], but scan legacy blobs as descriptors as
    /// well. They become binary columns that keep their legacy blob metadata.
    ///
    /// With `refuse_links`, [`Self::transform_batch`] fails for the descriptor of an External
    /// blob: another dataset could find another object under the same URI.
    pub fn try_new_for_copy(
        schema: &Schema,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
        refuse_links: bool,
    ) -> Result<Self> {
        RuntimeRewritePlan::try_new_for_copy(schema, input_schema, keep_row_addr, refuse_links)
            .map(Self)
    }

    /// Build a plan converting scanned descriptor batches (with `_rowaddr`) from `source`
    /// into writer-prepared batches for `target`, rebinding matching managed bases zero-copy.
    pub fn try_new_for_target(
        source: &Dataset,
        target: &Dataset,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
    ) -> Result<Self> {
        let source_table = source.table_view().to_table();
        let target_table = target.table_view().to_table();
        RuntimeRewritePlan::try_new_for_target(
            &source_table,
            &target_table,
            input_schema,
            keep_row_addr,
        )
        .map(Self)
    }

    #[cfg(test)]
    pub(in crate::dataset) fn with_sidecar_rewrite(
        self,
        sidecars: Arc<super::SidecarRewrite>,
    ) -> Self {
        Self(self.0.with_sidecar_rewrite(sidecars))
    }

    /// Schema of rewritten batches, for opening the destination writer.
    pub fn output_schema(&self) -> &SchemaRef {
        self.0.output_schema()
    }

    /// Split a scanned batch, without copying it, so that [`Self::transform_batch`] reads
    /// at most `max_bytes` of payloads for each part. A part has at least one row.
    pub fn split_by_payload(&self, batch: RecordBatch, max_bytes: u64) -> Result<Vec<RecordBatch>> {
        self.0.split_by_payload(batch, max_bytes)
    }

    /// Rewrite a batch using Blob payloads from `dataset`.
    ///
    /// `batch` must match the planned schema and contain valid, non-null `UInt64`
    /// row addresses from this dataset snapshot. These preconditions are not
    /// validated. Keep the snapshot alive until the output is committed.
    ///
    /// May read from storage. Batches can be transformed concurrently.
    pub async fn transform_batch(
        &self,
        dataset: &Arc<Dataset>,
        batch: RecordBatch,
    ) -> Result<RecordBatch> {
        let table = dataset.table_view().to_table();
        Box::pin(self.0.transform_batch(&table, batch)).await
    }
}

/// Prepare Blob v2 values in a batch for rewriting.
pub async fn transform_blob_v2_batch(
    dataset: &Arc<Dataset>,
    schema: &Schema,
    batch: RecordBatch,
    keep_row_addr: bool,
) -> Result<RecordBatch> {
    let table = dataset.table_view().to_table();
    Box::pin(lance_table_runtime::blob::transform_blob_v2_batch(
        &table,
        schema,
        batch,
        keep_row_addr,
    ))
    .await
}
