// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use futures::TryStreamExt;
use lance_core::ROW_OFFSET;

use super::{deletion_path, deletion_reads, number_table};
use crate::scan_fragments;

#[tokio::test]
async fn test_subset_scan_row_offset_reads_scanned_deletions() {
    let (_dir, table) = number_table(None, &[&[0_u32] as &[u32]; 4]).await;
    let projection = table
        .schema()
        .project_preserve_system_columns(&["i", ROW_OFFSET])
        .unwrap();
    let fragment = table.manifest().fragments[2].clone();
    table.state.object_store.io_stats_incremental();

    let stream = scan_fragments(
        &table.read_context(),
        vec![fragment],
        &projection,
        Default::default(),
    )
    .await
    .unwrap();
    let batches: Vec<_> = stream.try_collect().await.unwrap();
    // Each preceding fragment has one deleted row, so offsets start at 6.
    let offsets = batches[0][ROW_OFFSET].as_primitive::<UInt64Type>();
    assert_eq!(offsets.values(), &[6, 7, 8]);
    assert_eq!(deletion_reads(&table), [deletion_path(&table, 2)]);
}
