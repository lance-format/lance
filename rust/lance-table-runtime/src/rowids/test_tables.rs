// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Tables with chosen stable row IDs, for tests of row ID lookups.
//!
//! Column `i` holds each row's physical position in the table as it was written,
//! so a value names a row whatever ID it was given.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::Int32Type;
use arrow_array::{Array, Int32Array, RecordBatch, UInt64Array, cast::AsArray, record_batch};
use lance_core::cache::{LanceCache, QuickCacheBackend};
use lance_core::utils::address::RowAddress;
use lance_table::feature_flags::{Feature, FeatureChange};
use lance_table::format::{Fragment, RowIdMeta};
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::version::RowDatasetVersionSequence;
use lance_table::transaction::{Operation, Transaction, UpdateMap, UpdateMapEntry};
use roaring::RoaringTreemap;

use super::resolve::resolve_take_row_ids;
use super::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY,
    place_row_lineage,
};
use crate::take::{TakeOptions, TakeProjection, TakeSelection};
use crate::write::{InsertBuilder, WriteMode, WriteParams, apply_deletions};
use crate::{CommitBuilder, Table, TableSession};

/// Bind `table` to a new session with empty caches of the given capacities.
pub(super) fn cold_table(mut table: Table, index_bytes: usize, metadata_bytes: usize) -> Table {
    let session = session(
        index_bytes,
        metadata_bytes,
        table.state.session.store_registry(),
    );
    table.state.set_session(Arc::new(session));
    table
}

pub(super) fn session(
    index_bytes: usize,
    metadata_bytes: usize,
    registry: Arc<lance_io::storage::StorageRegistry>,
) -> TableSession {
    TableSession::with_caches(
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_shared_capacity(
            index_bytes,
        ))),
        LanceCache::with_backend(Arc::new(QuickCacheBackend::with_capacity(metadata_bytes))),
        registry,
    )
}

async fn commit(table: &Table, operation: Operation) -> Table {
    CommitBuilder::new(table)
        .execute(Transaction::new_from_version(table.version_id(), operation))
        .await
        .unwrap()
}

async fn write(uri: &str, batch: RecordBatch, rows_per_fragment: usize) -> Table {
    let params = WriteParams {
        enable_stable_row_ids: true,
        features: FeatureChange::enabling([Feature::InlineDeletions, Feature::SpilledRowLineage]),
        max_rows_per_file: rows_per_fragment,
        session: Some(Arc::new(session(1 << 20, 0, Default::default()))),
        ..Default::default()
    };
    InsertBuilder::new(uri)
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap()
}

fn numbers(rows: usize) -> RecordBatch {
    let values = Int32Array::from_iter_values(0..rows as i32);
    RecordBatch::try_from_iter([("i", Arc::new(values) as Arc<dyn Array>)]).unwrap()
}

/// Write the per-row lineage of later commits to data files, whatever its size.
async fn spill_lineage(table: &Table) -> Table {
    let entry = |key: &str, value: &str| UpdateMapEntry {
        key: key.into(),
        value: Some(value.into()),
    };
    let config = UpdateMap {
        update_entries: vec![
            entry(SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
            entry(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
        ],
        replace: false,
    };
    commit(
        table,
        Operation::UpdateConfig {
            config_updates: Some(config),
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    )
    .await
}

/// Commit `fragments` in place of the table's own.
pub(super) async fn replace_fragments(table: &Table, fragments: Vec<Fragment>) -> Table {
    let schema = table.schema().clone();
    commit(
        table,
        Operation::Merge {
            fragments,
            schema,
            preserves_nullability: true,
        },
    )
    .await
}

/// Give the row at each `(fragment index, offset)` the ID that `id_at` returns.
async fn assign_ids(table: &Table, id_at: impl Fn(usize, usize) -> u64) -> Table {
    let mut fragments = table.manifest.fragments.as_ref().clone();
    for (index, fragment) in fragments.iter_mut().enumerate() {
        let rows = fragment.physical_rows.unwrap();
        let ids = (0..rows).map(|offset| id_at(index, offset));
        let lineage = RowLineage {
            row_ids: RowIdSequence::try_from_iter(ids).unwrap(),
            created_at: RowDatasetVersionSequence::from_uniform_row_count(rows as u64, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(rows as u64, 1),
        };
        place_row_lineage(table, &lineage)
            .await
            .unwrap()
            .apply(fragment);
    }
    replace_fragments(table, fragments).await
}

/// 40 rows whose IDs equal their positions: in four fragments with inline IDs, or
/// in two with spilled ones.
pub(super) async fn numbered_table(spilled: bool) -> Table {
    if !spilled {
        return numbered_table_at("memory://").await;
    }
    let table = spill_lineage(&write("memory://", numbers(40), 20).await).await;
    let table = assign_ids(&table, |fragment, offset| (fragment * 20 + offset) as u64).await;
    assert!(
        table
            .fragments()
            .iter()
            .all(|fragment| matches!(fragment.row_id_meta, Some(RowIdMeta::Column)))
    );
    table
}

/// The table [`numbered_table`] returns for inline IDs, stored at `uri`.
pub(super) async fn numbered_table_at(uri: &str) -> Table {
    write(uri, numbers(40), 10).await
}

/// Four fragments of 10 rows with IDs out of order, within each fragment or, if
/// `overlapping`, across all of them.
pub(super) async fn shuffled_table(spilled: bool, overlapping: bool) -> Table {
    let mut table = numbered_table(false).await;
    if spilled {
        table = spill_lineage(&table).await;
    }
    assign_ids(&table, |number, offset| {
        if overlapping {
            ((number * 10 + offset) as u64 * 7) % 40
        } else {
            (number * 10 + (offset * 3) % 10) as u64
        }
    })
    .await
}

/// One fragment of 4096 rows with spilled IDs out of order.
pub(super) async fn large_shuffled_table() -> Table {
    let table = spill_lineage(&write("memory://", numbers(4096), 4096).await).await;
    assign_ids(&table, |_, offset| (offset as u64 * 2053) % 4096).await
}

/// Four fragments with spilled IDs dealt to them in turn.
pub(super) async fn interleaved_table(rows_per_fragment: usize) -> Table {
    let batch = numbers(4 * rows_per_fragment);
    let table = spill_lineage(&write("memory://", batch, rows_per_fragment).await).await;
    assign_ids(&table, |number, offset| (offset * 4 + number) as u64).await
}

/// The ID that [`grouped_table`] scatters to a physical position. `total` must not be a
/// multiple of 37, so that no ID repeats.
pub(super) fn scattered_id(position: usize, total: usize) -> u64 {
    ((position * 37 + 13) % total) as u64
}

/// `fragments` fragments with spilled IDs, repeated in column `key`, that either
/// overlap across all fragments or are disjoint ranges.
pub(super) async fn grouped_table(
    fragments: usize,
    rows_per_fragment: usize,
    overlapping: bool,
) -> Table {
    let total = fragments * rows_per_fragment;
    let id_at = |position| match overlapping {
        true => scattered_id(position, total),
        false => position as u64,
    };
    let keys = UInt64Array::from_iter_values((0..total).map(id_at));
    let batch = RecordBatch::try_from_iter([("key", Arc::new(keys) as Arc<dyn Array>)]).unwrap();
    let table = spill_lineage(&write("memory://", batch, rows_per_fragment).await).await;
    assign_ids(&table, |fragment, offset| {
        id_at(fragment * rows_per_fragment + offset)
    })
    .await
}

/// The address of the row at a physical position, live or deleted.
pub(super) fn address_of(table: &Table, position: usize) -> RowAddress {
    let mut offset = position;
    for fragment in table.fragments().iter() {
        let rows = fragment.physical_rows.unwrap();
        if offset < rows {
            return RowAddress::new_from_parts(fragment.id as u32, offset as u32);
        }
        offset -= rows;
    }
    panic!("the table has no row at position {position}");
}

/// Delete the rows at the physical positions that satisfy `predicate`.
pub(super) async fn delete(table: &mut Table, predicate: impl Fn(usize) -> bool) {
    let rows: usize = table
        .fragments()
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap())
        .sum();
    let addresses: RoaringTreemap = (0..rows)
        .filter(|position| predicate(*position))
        .map(|position| u64::from(address_of(table, position)))
        .collect();
    let applied = apply_deletions(table.view(), &addresses).await.unwrap();
    *table = commit(
        table,
        Operation::Delete {
            updated_fragments: applied.updated_fragments,
            deleted_fragment_ids: applied.removed_fragment_ids,
            predicate: "physical position".into(),
        },
    )
    .await;
}

/// Append `batch` as one fragment.
pub(super) async fn append(table: &mut Table, batch: RecordBatch) {
    let params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    *table = InsertBuilder::new(&*table)
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap();
}

/// Commit the contents of the version that `table` has checked out.
pub(super) async fn restore(table: &mut Table) {
    let version = table.version_id();
    *table = commit(table, Operation::Restore { version }).await;
}

/// Move the row with ID `id`, now at `position`, to a new fragment, as an update does.
pub(super) async fn move_row(table: &mut Table, id: u64, position: usize) {
    delete(table, |candidate| candidate == position).await;
    append(table, record_batch!(("key", UInt64, [id])).unwrap()).await;
    let mut fragments = table.manifest.fragments.as_ref().clone();
    let lineage = RowLineage {
        row_ids: RowIdSequence::from([id].as_slice()),
        created_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
    };
    place_row_lineage(table, &lineage)
        .await
        .unwrap()
        .apply(fragments.last_mut().unwrap());
    *table = replace_fragments(table, fragments).await;
}

/// Resolve `ids` and read `column` at the addresses that have a live row.
pub(super) async fn take_column(table: &Table, ids: &[u64], column: &str) -> Arc<dyn Array> {
    let addresses: Vec<u64> = resolve_take_row_ids(table.view(), ids, true)
        .await
        .unwrap()
        .unwrap()
        .into_iter()
        .flatten()
        .map(u64::from)
        .collect();
    let schema = table.schema().project(&[column]).unwrap();
    let projection = TakeProjection::try_new(Arc::new(table.clone()), &schema).unwrap();
    let batch = table
        .take_with_options(
            TakeSelection::RowAddresses(&addresses),
            &projection,
            TakeOptions::default(),
        )
        .await
        .unwrap();
    batch[column].clone()
}

/// [`take_column`] for column `i`.
pub(super) async fn take_values(table: &Table, ids: &[u64]) -> Vec<i32> {
    let values = take_column(table, ids, "i").await;
    values.as_primitive::<Int32Type>().values().to_vec()
}
