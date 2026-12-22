// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::RecordBatch;
use futures::{FutureExt, future::BoxFuture};
use lance_core::{Result, datatypes::Schema};
use lance_table_runtime::blob as runtime;

use crate::Dataset;

pub use runtime::{
    BlobMaterializationAdmission, BlobMaterializationContext, MaterializedBlobBatch,
    blob_v2_descriptor_schema, public_blob_v2_binary_output_schema, schema_has_blob_v2_binary_view,
    split_batch_by_bytes,
};

pub fn materialize_blob_v2_binary_batch_with_admission<'a>(
    dataset: &'a Arc<Dataset>,
    output_schema: &'a Schema,
    batch: RecordBatch,
    context: &'a Arc<BlobMaterializationContext>,
    admission: BlobMaterializationAdmission,
) -> BoxFuture<'a, Result<MaterializedBlobBatch>> {
    async move {
        let table = dataset.table_view().to_table();
        runtime::materialize_blob_v2_binary_batch_with_admission(
            &table,
            output_schema,
            batch,
            context,
            admission,
        )
        .await
    }
    .boxed()
}

/// Materializes the parts of one logical batch under a single admission; see
/// [`runtime::materialize_blob_v2_binary_batches_with_admission`].
pub fn materialize_blob_v2_binary_batches_with_admission<'a>(
    dataset: &'a Arc<Dataset>,
    output_schema: &'a Schema,
    batches: Vec<RecordBatch>,
    context: &'a Arc<BlobMaterializationContext>,
    admission: BlobMaterializationAdmission,
) -> BoxFuture<'a, Result<Vec<MaterializedBlobBatch>>> {
    async move {
        let table = dataset.table_view().to_table();
        runtime::materialize_blob_v2_binary_batches_with_admission(
            &table,
            output_schema,
            batches,
            context,
            admission,
        )
        .await
    }
    .boxed()
}
