// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_core::utils::address::RowAddress;

use super::{deletion_path, deletion_reads, number_table};
use crate::caches::DSMetadataCache;
use crate::take::row_offsets_to_row_addresses;

#[tokio::test]
async fn test_offset_mapping_reuses_deletions_read_for_missing_count() {
    let (_dir, mut table) = number_table(None, &[&[0], &[0]]).await;
    table.state.metadata_cache = Arc::new(DSMetadataCache::no_cache());
    let manifest = Arc::make_mut(&mut table.manifest);
    for fragment in Arc::make_mut(&mut manifest.fragments) {
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = None;
    }
    table.state.object_store.io_stats_incremental();

    let addresses = row_offsets_to_row_addresses(&table.get_fragments(), &[5, 0, 5, 6])
        .await
        .unwrap();
    let last_row = u64::from(RowAddress::new_from_parts(1, 3));
    assert_eq!(
        addresses,
        [last_row, 1, last_row, RowAddress::TOMBSTONE_ROW]
    );
    let mut actual_paths = deletion_reads(&table);
    actual_paths.sort_unstable();
    assert_eq!(
        actual_paths,
        [deletion_path(&table, 0), deletion_path(&table, 1)]
    );
}
