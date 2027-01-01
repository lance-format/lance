// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use datafusion::execution::SendableRecordBatchStream;
use datafusion::execution::memory_pool::MemoryPool;
use lance_index::scalar::bitmap::BitmapIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{CreatedIndex, OldIndexDataFilter};
use lance_table::format::IndexMetadata;

use super::segment_merge::open_sources;
use crate::{Dataset, Result};

/// Open the given bitmap `segments` and k-way merge their postings, together
/// with `new_data`, into a single bitmap index written to `new_store`.
#[allow(clippy::too_many_arguments)]
pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    new_data: SendableRecordBatchStream,
    new_store: &LanceIndexStore,
    old_data_filters: &[Option<OldIndexDataFilter>],
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
    memory_pool: Arc<dyn MemoryPool>,
) -> Result<CreatedIndex> {
    let source_indices =
        open_sources::<BitmapIndex>(dataset, field_path, segments, staged, "Bitmap").await?;
    BitmapIndex::merge_segments_with_memory_pool(
        &source_indices,
        new_data,
        new_store,
        old_data_filters,
        memory_pool,
    )
    .await
}
