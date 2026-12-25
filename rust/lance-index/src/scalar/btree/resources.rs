// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Canonical B-tree page output from independently accounted sorted batches.

use std::sync::Arc;

use arrow_array::{RecordBatch, UInt32Array, new_empty_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::StreamExt;
use lance_core::{Error, ROW_ADDR, Result, utils::tokio::MemoryOwned};
use lance_encoding::utils::batch::ResourceBatchStream;

use super::{
    BATCH_SIZE_META_KEY, BTREE_IDS_COLUMN, BTREE_LOOKUP_NAME, BTREE_PAGES_NAME,
    BTREE_VALUES_COLUMN, RANGE_PARTITIONED_META_KEY, VALUE_COLUMN_NAME,
};
use crate::{
    resources::IndexBuildResources,
    scalar::{IndexFile, IndexStore},
};

struct PageInput {
    batch: MemoryOwned<RecordBatch>,
    _schemas: Arc<MemoryOwned<(SchemaRef, SchemaRef)>>,
}

/// Write a canonical current B-tree from accounted, value-sorted batches.
///
/// The caller must sort ascending with nulls first, and account scan/decoding
/// and sorting before constructing `batches`. This function budgets rechunking,
/// page and lookup output through `resources`; it does not make an unaccounted
/// upstream stream bounded. Historical distributed shards use their existing
/// writer. Output stores must implement resource-aware file creation.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::Result;
/// # use lance_encoding::utils::batch::ResourceBatchStream;
/// # use lance_index::{resources::IndexBuildResources, scalar::{IndexFile, IndexStore, btree::train_btree_index_with_resources}};
/// async fn write(batches: ResourceBatchStream, store: &dyn IndexStore,
///     resources: Arc<IndexBuildResources>) -> Result<Vec<IndexFile>> {
///     train_btree_index_with_resources(batches, store, resources).await
/// }
/// ```
pub async fn train_btree_index_with_resources(
    mut batches: ResourceBatchStream,
    index_store: &dyn IndexStore,
    resources: Arc<IndexBuildResources>,
) -> Result<Vec<IndexFile>> {
    let batch_size = u32::try_from(batches.target_rows()).map_err(|_| {
        Error::invalid_input(format!(
            "BTree batch_size={} exceeds maximum page rows={}",
            batches.target_rows(),
            u32::MAX,
        ))
    })?;
    let input_schema = batches.schema_owner().clone();
    let value_type = input_schema
        .value()
        .field_with_name(VALUE_COLUMN_NAME)?
        .data_type();
    let row_addr_type = input_schema.value().field_with_name(ROW_ADDR)?.data_type();
    if row_addr_type != &DataType::UInt64 {
        return Err(Error::invalid_input(format!(
            "BTree {ROW_ADDR} requires UInt64, got {row_addr_type}"
        )));
    }
    let pool = resources.scratch_memory_pool();
    if !Arc::ptr_eq(&pool, batches.memory_reserver()) {
        return Err(Error::invalid_input(
            "BTree batches and output must share one operation memory pool",
        ));
    }
    if batches.fixed_rows().is_none() {
        // Readers address a page as page_idx * batch_size. Byte-limited input
        // batches are transport chunks, not independently addressable pages.
        let rows = batches.target_rows();
        let control = pool.reserve("BTree fixed page adapter", 4096)?;
        let source =
            futures::stream::try_unfold((batches, control), |(mut batches, control)| async move {
                batches
                    .next_batch()
                    .await
                    .map(|batch| batch.map(|batch| (batch, (batches, control))))
            })
            .boxed();
        batches = ResourceBatchStream::try_new(source, input_schema.clone(), pool.clone(), rows)?;
    }
    // All schema strings are fixed except a timestamp's shared timezone, owned
    // by input_schema. Keep that owner through output finalization as well.
    let schemas = Arc::new(
        MemoryOwned::try_new(pool.as_ref(), "BTree output schemas", 16384, || {
            let pages = Arc::new(Schema::new(vec![
                Field::new(BTREE_VALUES_COLUMN, value_type.clone(), true),
                Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
            ]));
            let mut lookup = Schema::new(vec![
                Field::new("min", value_type.clone(), true),
                Field::new("max", value_type.clone(), true),
                Field::new("null_count", DataType::UInt32, false),
                Field::new("page_idx", DataType::UInt32, false),
            ]);
            lookup
                .metadata
                .insert(BATCH_SIZE_META_KEY.to_owned(), batch_size.to_string());
            lookup
                .metadata
                .insert(RANGE_PARTITIONED_META_KEY.to_owned(), false.to_string());
            Ok((pages, Arc::new(lookup)))
        })?
        .with_owner(input_schema.clone())?,
    );
    let mut pages = index_store
        .new_index_file_with_resources(
            BTREE_PAGES_NAME,
            schemas.value().0.clone(),
            resources.clone(),
        )
        .await?;
    let mut lookup = index_store
        .new_index_file_with_resources(BTREE_LOOKUP_NAME, schemas.value().1.clone(), resources)
        .await?;
    let mut page_number = 0_u64;
    while let Some(batch) = batches.next_batch().await? {
        let page_idx = u32::try_from(page_number).map_err(|_| {
            Error::invalid_input(format!(
                "BTree page_number={page_number} exceeds maximum page index={}",
                u32::MAX,
            ))
        })?;
        let batch = Arc::new(MemoryOwned::try_new(
            pool.as_ref(),
            "BTree input owner",
            1024,
            || {
                Ok(PageInput {
                    batch,
                    _schemas: schemas.clone(),
                })
            },
        )?);
        let values = batch
            .value()
            .batch
            .value()
            .column_by_name(VALUE_COLUMN_NAME)
            .ok_or_else(|| Error::invalid_input("BTree input is missing value column"))?;
        let ids = batch
            .value()
            .batch
            .value()
            .column_by_name(ROW_ADDR)
            .ok_or_else(|| Error::invalid_input("BTree input is missing row address column"))?;
        let rows = values.len();
        let null_count = u32::try_from(values.null_count())
            .map_err(|_| Error::invalid_input("BTree page null count exceeds UInt32"))?;
        // The two lookup slices retain their full page owner. No scalar-key
        // conversion or uncharged allocation proportional to a key is needed.
        let statistic = MemoryOwned::try_new(pool.as_ref(), "BTree lookup row", 8192, || {
            Ok(RecordBatch::try_new(
                schemas.value().1.clone(),
                vec![
                    values.slice(0, 1),
                    values.slice(rows - 1, 1),
                    Arc::new(UInt32Array::from(vec![null_count])),
                    Arc::new(UInt32Array::from(vec![page_idx])),
                ],
            )?)
        })?
        .with_owner(batch.clone())?;
        let page = MemoryOwned::try_new(pool.as_ref(), "BTree page columns", 4096, || {
            Ok(RecordBatch::try_new(
                schemas.value().0.clone(),
                vec![values.clone(), ids.clone()],
            )?)
        })?
        .with_owner(batch.clone())?;
        let (page, owner) = page.into_parts();
        pages
            .write_record_batch_with_resources(Arc::new(owner), page)
            .await?;
        let (statistic, owner) = statistic.into_parts();
        lookup
            .write_record_batch_with_resources(Arc::new(owner), statistic)
            .await?;
        page_number = page_number
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("BTree page count overflow"))?;
    }
    if page_number == 0 {
        let empty = MemoryOwned::try_new(pool.as_ref(), "BTree empty lookup", 8192, || {
            Ok(RecordBatch::try_new(
                schemas.value().1.clone(),
                vec![
                    new_empty_array(value_type),
                    new_empty_array(value_type),
                    new_empty_array(&DataType::UInt32),
                    new_empty_array(&DataType::UInt32),
                ],
            )?)
        })?
        .with_owner(schemas.clone())?;
        let (empty, owner) = empty.into_parts();
        lookup
            .write_record_batch_with_resources(Arc::new(owner), empty)
            .await?;
    }
    let pages = pages.finish().await?;
    let lookup = lookup.finish().await?;
    Ok(vec![pages, lookup])
}
