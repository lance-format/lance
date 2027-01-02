// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lazy handles and planned reads for blob payloads stored by a table.

mod clone;
#[doc(hidden)]
pub mod evacuation;
mod external;
mod file;
#[doc(hidden)]
pub mod locate;
pub(crate) mod managed;
mod materialize;
mod prepared;
mod read;
mod ref_summary;
mod rewrite;
mod sidecar;
mod types;
mod write;
mod write_sources;

#[doc(hidden)]
pub use clone::{
    copy_blob_columns, copy_blob_columns_with_initial_lock, copy_blob_columns_with_requirements,
};
pub(crate) use external::ExternalBaseCandidate;
#[doc(hidden)]
pub use external::{
    ExternalBaseResolver, live_list_items, validate_external_blob_references,
    validate_updated_external_blob_references,
};
pub use managed::preserve_managed_descriptors;
#[doc(hidden)]
pub use managed::{
    ColumnBlobReferences, blob_leaf_paths, column_blob_references, field_contains_blob,
    managed_clone_references, managed_clone_requirements, managed_column_extents,
    managed_column_reference_batches, managed_column_references, managed_references,
    stored_blob_rows,
};
pub use materialize::{
    BlobMaterializationAdmission, BlobMaterializationContext, MaterializedBlobBatch,
    blob_v2_descriptor_schema, materialize_blob_v2_binary_batch,
    materialize_blob_v2_binary_batch_with_admission, materialize_blob_v2_binary_batch_with_context,
    materialize_blob_v2_binary_batches_with_admission, public_blob_v2_binary_output_schema,
    schema_has_blob_v2_binary_view, split_batch_by_bytes,
};
pub(crate) use materialize::{
    collect_batch_buffers, split_and_dictionary_memory_size, split_batch_by_bytes_with_observer,
    unique_batch_memory_size,
};
pub use prepared::{prepared_blob_batch_to_descriptors, prepared_blob_ids, prepared_sidecar_bytes};
pub use rewrite::{BlobV2BatchRewritePlan, field_contains_blob_v2, transform_blob_v2_batch};
#[doc(hidden)]
pub use sidecar::SidecarRewrite;
#[doc(hidden)]
pub use types::BlobIdAllocator;
pub use types::{
    BlobArrayBuilder, BlobDescriptor, BlobDescriptorArrayBuilder, BlobDescriptorColumn,
    BlobFieldOptions, BlobRange, DedicatedBlobWriter, ManagedBlobWriter, PackedBlobWriter,
    blob_field, blob_field_with_options,
};
#[doc(hidden)]
pub use types::{
    blob_v2_layout, blob_v2_shape_error, logical_to_prepared_blob_field,
    logical_to_prepared_blob_schema, prepared_blob_field_with_metadata,
    prepared_to_descriptor_blob_schema, prepared_to_logical_blob_schema,
    sidecar_path_for_data_file, validate_prepared_blob_array,
};
pub use write::{BlobPayloadInventory, BlobPreprocessor};
pub use write_sources::BlobWriteSources;
#[cfg(test)]
mod test_util;

pub use file::BlobFile;
use locate::collect_blob_v2_descriptor_files;
pub use read::{
    BlobRangeRequest, BlobReadRange, ReadBlob, ReadBlobFile, ReadBlobFilesBuilder,
    ReadBlobFilesStream, ReadBlobRange, ReadBlobRangesBuilder, ReadBlobRangesStream,
    ReadBlobsBuilder, ReadBlobsStream, read_blob_file_ranges, read_blob_files,
};

/// Payload execution shared with callers that already hold descriptors.
#[doc(hidden)]
pub mod execution {
    pub use super::read::{
        BlobEntry, IndexedReadBlob, ReadBlobsExecution, execute_blob_entries_with_execution,
    };
}

#[doc(hidden)]
pub mod thresholds;

impl crate::Table {
    /// Resolve already-scanned Blob V2 descriptors to lazy payload handles.
    ///
    /// `field_id` identifies the original Blob V2 leaf. Each `fragment_ids`
    /// entry identifies the descriptor's original fragment in this table version.
    /// Selected leaves of a list can repeat their root row's fragment ID. Results
    /// preserve input order, duplicates, and null versus empty values.
    /// If an overlay updates this field in a selected fragment, use
    /// [`Self::locate_blobs`] with physical row addresses to identify the source file.
    ///
    /// This does not read descriptors or payload bytes. Unknown external lengths
    /// may require metadata requests. Retain the source snapshot and external
    /// objects until every consumer finishes; handles do not prevent cleanup.
    ///
    /// ```
    /// # use arrow_array::StructArray;
    /// # use lance_table_runtime::Table;
    /// # async fn example(table: &Table, field_id: u32, fragments: &[u32], descriptions: &StructArray)
    /// #     -> lance_core::Result<()> {
    /// let files = table.open_blob_files(field_id, fragments, descriptions).await?;
    /// let payloads = lance_table_runtime::blob::read_blob_files(files.iter().map(Option::as_ref))
    ///     .execute().await?;
    /// # let _ = payloads;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn open_blob_files(
        &self,
        field_id: u32,
        fragment_ids: &[u32],
        descriptions: &arrow_array::StructArray,
    ) -> lance_core::Result<Vec<Option<BlobFile>>> {
        locate::open_blob_files(self, field_id, fragment_ids, descriptions).await
    }
}
