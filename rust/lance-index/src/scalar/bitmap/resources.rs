// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Current-format bitmap construction with one accounted posting at a time.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, btree_map::Entry},
    sync::Arc,
};

use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow_array::{Array, BinaryArray, RecordBatch, cast::AsArray};
use arrow_ord::ord::make_comparator;
use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions};
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::{
    Error, ROW_ADDR, Result,
    utils::{
        address::RowAddress,
        tokio::{MemoryOwned, cpu_task_with_resources},
    },
};
use lance_encoding::utils::batch::ResourceBatchStream;
use lance_select::RowAddrTreeMap;

use super::{BITMAP_LOOKUP_NAME, INDEX_STATS_METADATA_KEY};
use crate::{
    resources::IndexBuildResources,
    scalar::{IndexFile, IndexStore, IndexWriter, registry::VALUE_COLUMN_NAME},
};

pub(in crate::scalar) struct Posting {
    pub(in crate::scalar) bitmap: RowAddrTreeMap,
    containers: BTreeMap<(u32, u16), usize>,
    resident_bytes: usize,
    #[cfg(test)]
    container_lookups: usize,
    reservation: MemoryReservation,
}

impl Posting {
    // Roaring 0.11 stores up to 4096 values in a growing Vec<u16>, then
    // promotes the array to a fixed-size bitset. Inserting a single address
    // never creates a run container.
    const ARRAY_LIMIT: usize = 4096;
    const BITSET_BYTES: usize = 8192;

    pub(in crate::scalar) fn new(resources: &IndexBuildResources) -> Self {
        Self {
            bitmap: RowAddrTreeMap::new(),
            containers: BTreeMap::new(),
            resident_bytes: 0,
            #[cfg(test)]
            container_lookups: 0,
            reservation: resources.reservation("bitmap current posting", false),
        }
    }

    pub(in crate::scalar) fn insert(&mut self, address: u64) -> Result<()> {
        let row_address = RowAddress::from(address);
        let fragment = row_address.fragment_id();
        let container = (row_address.row_offset() >> 16) as u16;
        #[cfg(test)]
        {
            self.container_lookups += 1;
        }
        let entry = self.containers.entry((fragment, container));
        let count = match &entry {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(_) => 0,
        };
        if count > Self::ARRAY_LIMIT {
            self.bitmap.insert(address);
            return Ok(());
        }
        let bitmap = self.bitmap.get_fragment_bitmap(fragment);
        if bitmap.is_some_and(|bitmap| bitmap.contains(row_address.row_offset())) {
            return Ok(());
        }

        // Include both B-tree maps and the geometric growth and temporary
        // reallocation of Roaring's container vector in the descriptor bound.
        let descriptors = usize::from(bitmap.is_none()) * 1024 + usize::from(count == 0) * 512;
        let (old_array, new_store, temporary) = match count {
            0 => (0, 8, 0),
            // The array first grows to 8192 entries, then the bitset is
            // allocated before the array is dropped.
            Self::ARRAY_LIMIT => (
                Self::BITSET_BYTES,
                Self::BITSET_BYTES,
                2 * Self::BITSET_BYTES,
            ),
            count if count >= 4 && count.is_power_of_two() => (count * 2, count * 4, count * 2),
            _ => (0, 0, 0),
        };
        let resident = self
            .resident_bytes
            .checked_add(descriptors + new_store - old_array)
            .ok_or_else(|| Error::invalid_input("bitmap posting resident size overflow"))?;
        let required = resident
            .checked_add(temporary)
            .ok_or_else(|| Error::invalid_input("bitmap posting insertion workspace overflow"))?;
        if required > self.reservation.size() {
            self.reservation
                .try_resize(required)
                .map_err(|source| Error::External {
                    source: Box::new(source),
                })?;
        }

        self.bitmap.insert(address);
        *entry.or_default() = count + 1;
        self.resident_bytes = resident;
        Ok(())
    }
}

struct Group {
    posting: Posting,
    key: Arc<MemoryOwned<RecordBatch>>,
    row: usize,
}

async fn emit(
    group: Group,
    schema: Arc<MemoryOwned<SchemaRef>>,
    writer: &mut dyn IndexWriter,
    resources: &IndexBuildResources,
) -> Result<()> {
    let pool = resources.scratch_memory_pool();
    let size = group.posting.bitmap.serialized_size();
    let length = i32::try_from(size).map_err(|_| {
        Error::invalid_input(format!(
            "bitmap posting serialized_bytes={size} exceeds Binary offset limit={}",
            i32::MAX,
        ))
    })?;
    let workspace = size
        .checked_add(8192)
        .ok_or_else(|| Error::invalid_input("bitmap serialized output workspace overflow"))?;
    let output_owner = Arc::new(MemoryOwned::try_new(
        pool.as_ref(),
        "bitmap key output owner",
        2048,
        || Ok((group.key.clone(), schema.clone())),
    )?);
    let allowance = Arc::new(
        MemoryOwned::try_new(pool.as_ref(), "bitmap serialized output", workspace, || {
            Ok(())
        })?
        .with_owner(output_owner)?,
    );
    let batch = if size < 256 * 1024 {
        let batch = serialize_group(&group, schema.value(), size, length)?;
        drop(group);
        batch
    } else {
        let input = Arc::new(MemoryOwned::try_new(
            pool.as_ref(),
            "bitmap serialization input",
            2048,
            || Ok(group),
        )?);
        // Both the posting and output allowance stay in the task's retained
        // owner. The CPU closure never owns a last native reservation, even if
        // serialization panics or its outer await is cancelled.
        let owners = Arc::new(MemoryOwned::try_new(
            pool.as_ref(),
            "bitmap serialization owners",
            2048,
            || Ok((input.clone(), allowance.clone())),
        )?);
        let serialize_input = input.clone();
        let serialized = cpu_task_with_resources(
            pool.clone(),
            "bitmap posting serialization",
            4096,
            owners,
            move || serialize_group(serialize_input.value(), schema.value(), size, length),
        )?
        .await?;
        let (batch, temporary) = serialized.into_parts();
        drop(temporary);
        drop(input);
        batch
    };
    // Retain only the serialized bytes, key parent and schema while encoding;
    // the current posting can be freed before writing starts.
    let output = Arc::new(
        MemoryOwned::try_new(pool.as_ref(), "bitmap serialized batch", 0, || Ok(batch))?
            .with_owner(allowance)?,
    );
    writer
        .write_record_batch_with_resources(output.clone(), output.value().clone())
        .await?;
    Ok(())
}

fn serialize_group(
    group: &Group,
    schema: &SchemaRef,
    size: usize,
    length: i32,
) -> Result<RecordBatch> {
    let mut bytes = Vec::with_capacity(size);
    group.posting.bitmap.serialize_into(&mut bytes)?;
    if bytes.len() != size {
        return Err(Error::internal(
            "bitmap posting serialized size changed during immutable serialization",
        ));
    }
    let bitmaps = BinaryArray::new(
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, length])),
        Buffer::from_vec(bytes),
        None,
    );
    let keys = group
        .key
        .value()
        .column_by_name(VALUE_COLUMN_NAME)
        .ok_or_else(|| Error::invalid_input("bitmap source is missing value column"))?
        .slice(group.row, 1);
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![keys, Arc::new(bitmaps)],
    )?)
}

/// Write a canonical bitmap from accounted, ascending/nulls-first batches.
///
/// The caller must account source decoding and sorting. Only one current key
/// and posting are retained; output stores must support resource-aware files.
/// Posting growth is admitted before insertion. A single posting/value whose
/// serialization and encoding cannot fit returns a contextual resource error.
/// Input batches carry UInt64 physical row addresses in [`ROW_ADDR`].
/// Historical shard writers and cached maintenance readers are unchanged.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::Result;
/// # use lance_encoding::utils::batch::ResourceBatchStream;
/// # use lance_index::{resources::IndexBuildResources,
/// # scalar::{IndexFile, IndexStore, bitmap::train_bitmap_index_with_resources}};
/// async fn write(source: ResourceBatchStream, store: &dyn IndexStore,
///     resources: Arc<IndexBuildResources>) -> Result<IndexFile> {
///     train_bitmap_index_with_resources(source, store, resources).await
/// }
/// ```
pub async fn train_bitmap_index_with_resources(
    batches: ResourceBatchStream,
    store: &dyn IndexStore,
    resources: Arc<IndexBuildResources>,
) -> Result<IndexFile> {
    write_bitmap_index_with_resources(batches, store, resources)
        .await?
        .finish(HashMap::new())
        .await
}

pub(in crate::scalar) struct BitmapOutput {
    pub(in crate::scalar) writer: Box<dyn IndexWriter>,
    num_bitmaps: u64,
    _metadata: Box<dyn Send + Sync>,
}

impl BitmapOutput {
    pub(in crate::scalar) async fn finish(
        mut self,
        mut metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        metadata.insert(
            INDEX_STATS_METADATA_KEY.to_owned(),
            format!("{{\"num_bitmaps\":{}}}", self.num_bitmaps),
        );
        self.writer.finish_with_metadata(metadata).await
    }
}

// A wrapper such as LabelList appends its admitted global state after the
// sorted postings drain, before publishing the same canonical bitmap file.
pub(in crate::scalar) async fn write_bitmap_index_with_resources(
    mut batches: ResourceBatchStream,
    store: &dyn IndexStore,
    resources: Arc<IndexBuildResources>,
) -> Result<BitmapOutput> {
    let pool = resources.scratch_memory_pool();
    if !Arc::ptr_eq(&pool, batches.memory_reserver()) {
        return Err(Error::invalid_input(
            "bitmap source and output must share one operation memory pool",
        ));
    }
    let input_schema = batches.schema_owner().clone();
    let value_type = input_schema
        .value()
        .field_with_name(VALUE_COLUMN_NAME)?
        .data_type();
    let id_type = input_schema.value().field_with_name(ROW_ADDR)?.data_type();
    if id_type != &DataType::UInt64 {
        return Err(Error::invalid_input(format!(
            "bitmap {ROW_ADDR} requires UInt64, got {id_type}"
        )));
    }
    let _state = pool.reserve("bitmap build driver", 16384)?;
    let schema = Arc::new(
        MemoryOwned::try_new(pool.as_ref(), "bitmap output schema", 8192, || {
            Ok(Arc::new(Schema::new(vec![
                Field::new("keys", value_type.clone(), true),
                Field::new("bitmaps", DataType::Binary, true),
            ])))
        })?
        .with_owner(input_schema)?,
    );
    let mut writer = store
        .new_index_file_with_resources(
            BITMAP_LOOKUP_NAME,
            schema.value().clone(),
            resources.clone(),
        )
        .await?;
    let mut current: Option<Group> = None;
    let mut num_bitmaps = 0_u64;
    while let Some(batch) = batches.next_batch().await? {
        let batch = Arc::new(batch);
        let values = batch
            .value()
            .column_by_name(VALUE_COLUMN_NAME)
            .ok_or_else(|| Error::invalid_input("bitmap input is missing value column"))?;
        let ids = batch
            .value()
            .column_by_name(ROW_ADDR)
            .and_then(|array| array.as_primitive_opt::<arrow_array::types::UInt64Type>())
            .ok_or_else(|| Error::invalid_input("bitmap input is missing UInt64 row addresses"))?;
        if ids.null_count() != 0 {
            return Err(Error::invalid_input(
                "bitmap row addresses must not contain nulls",
            ));
        }
        let mut row = 0;
        while row < batch.value().num_rows() {
            if let Some(group) = current.as_ref() {
                let keys = group
                    .key
                    .value()
                    .column_by_name(VALUE_COLUMN_NAME)
                    .ok_or_else(|| Error::invalid_input("bitmap current key column is missing"))?;
                match make_comparator(keys.as_ref(), values.as_ref(), SortOptions::default())?(
                    group.row, row,
                ) {
                    Ordering::Greater => {
                        return Err(Error::invalid_input(
                            "bitmap input must be sorted ascending with nulls first",
                        ));
                    }
                    Ordering::Less => {
                        let group = current
                            .take()
                            .ok_or_else(|| Error::internal("bitmap current posting disappeared"))?;
                        emit(group, schema.clone(), writer.as_mut(), &resources).await?;
                        num_bitmaps = num_bitmaps
                            .checked_add(1)
                            .ok_or_else(|| Error::invalid_input("bitmap key count overflow"))?;
                    }
                    Ordering::Equal => {}
                }
            }
            if current.is_none() {
                current = Some(Group {
                    posting: Posting::new(&resources),
                    key: batch.clone(),
                    row,
                });
            }
            let group = current
                .as_mut()
                .ok_or_else(|| Error::internal("bitmap posting missing after initialization"))?;
            let keys = group
                .key
                .value()
                .column_by_name(VALUE_COLUMN_NAME)
                .ok_or_else(|| Error::invalid_input("bitmap current key column is missing"))?;
            let compare = make_comparator(keys.as_ref(), values.as_ref(), SortOptions::default())?;
            let mut end = row
                .checked_add(1)
                .ok_or_else(|| Error::invalid_input("bitmap input row offset overflow"))?;
            while end < batch.value().num_rows() && compare(group.row, end).is_eq() {
                end = end
                    .checked_add(1)
                    .ok_or_else(|| Error::invalid_input("bitmap group row count overflow"))?;
            }
            for &address in &ids.values()[row..end] {
                group.posting.insert(address)?;
            }
            row = end;
        }
    }
    if let Some(group) = current {
        emit(group, schema, writer.as_mut(), &resources).await?;
        num_bitmaps = num_bitmaps
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("bitmap key count overflow"))?;
    }
    let metadata = pool.reserve("bitmap final metadata", 8192)?;
    Ok(BitmapOutput {
        writer,
        num_bitmaps,
        _metadata: metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::IndexBuildOptions;
    use arrow_array::StringArray;
    use async_trait::async_trait;
    use datafusion_execution::memory_pool::MemoryLimit;
    use lance_io::spill::LocalSpillStore;
    use lance_select::RowAddrSelection;

    #[derive(Default)]
    struct CapturedWriter {
        batch: Option<RecordBatch>,
        owner: Option<Arc<dyn Send + Sync>>,
    }

    #[async_trait]
    impl IndexWriter for CapturedWriter {
        async fn write_record_batch(&mut self, _batch: RecordBatch) -> Result<u64> {
            Err(Error::internal("expected accounted bitmap output"))
        }

        async fn write_record_batch_with_resources(
            &mut self,
            owner: Arc<dyn Send + Sync>,
            batch: RecordBatch,
        ) -> Result<u64> {
            self.batch = Some(batch);
            self.owner = Some(owner);
            Ok(0)
        }

        async fn finish(&mut self) -> Result<IndexFile> {
            Err(Error::internal("capture writer cannot finish a file"))
        }

        async fn finish_with_metadata(
            &mut self,
            _metadata: HashMap<String, String>,
        ) -> Result<IndexFile> {
            self.finish().await
        }
    }

    #[tokio::test]
    async fn resource_bitmap_large_serialization_releases_posting_before_output() {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(64 * 1024 * 1024),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let pool = resources.scratch_memory_pool();
        let schema = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "test bitmap schema", 8192, || {
                Ok(Arc::new(Schema::new(vec![
                    Field::new("keys", DataType::Utf8, true),
                    Field::new("bitmaps", DataType::Binary, true),
                ])))
            })
            .unwrap(),
        );
        let key = Arc::new(
            MemoryOwned::try_new(pool.as_ref(), "test bitmap key", 8192, || {
                RecordBatch::try_from_iter(vec![(
                    VALUE_COLUMN_NAME,
                    Arc::new(StringArray::from(vec!["key"])) as _,
                )])
                .map_err(Into::into)
            })
            .unwrap(),
        );
        let mut posting = Posting::new(&resources);
        let fragments = 16384;
        for fragment in 0..fragments {
            posting.insert((fragment as u64) << 32).unwrap();
        }
        let posting_bytes = posting.reservation.size();
        assert!(posting.bitmap.serialized_size() >= 256 * 1024);
        let mut writer = CapturedWriter::default();
        emit(
            Group {
                posting,
                key,
                row: 0,
            },
            schema,
            &mut writer,
            &resources,
        )
        .await
        .unwrap();
        assert!(resources.memory_pool().reserved() < posting_bytes);
        let batch = writer.batch.as_ref().unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch["keys"].as_string::<i32>().value(0), "key");
        let bytes = batch["bitmaps"].as_binary::<i32>().value(0);
        assert!(bytes.len() >= 256 * 1024);
        let actual = RowAddrTreeMap::deserialize_from(bytes).unwrap();
        assert!(
            actual
                .into_addr_iter()
                .eq((0..fragments).map(|fragment| (fragment as u64) << 32))
        );
        assert!(resources.memory_pool().reserved() > bytes.len());
        drop(writer);
        assert_eq!(resources.memory_pool().reserved(), 0);
    }

    #[test]
    fn bitmap_posting_touches_only_the_inserted_container() {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(8 * 1024 * 1024),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let mut posting = Posting::new(&resources);
        let mut addresses = (0..8193).collect::<Vec<u64>>();
        for fragment in 1..=64 {
            for container in 0..16 {
                addresses.push((fragment << 32) | (container << 16));
            }
        }
        for &address in addresses.iter().rev().chain(&addresses) {
            posting.insert(address).unwrap();
        }
        assert_eq!(posting.container_lookups, addresses.len() * 2);
        let allocated = posting
            .bitmap
            .iter()
            .map(|(_, selection)| match selection {
                RowAddrSelection::Partial(bitmap) => {
                    let stats = bitmap.statistics();
                    // Roaring 0.11 reports array capacity in units of four
                    // bytes and bitset capacity in bits.
                    stats.n_bytes_array_containers / 2
                        + stats.n_bytes_bitset_containers / 8
                        + stats.n_bytes_run_containers
                        + u64::from(stats.n_containers) * 512
                        + 1024
                }
                RowAddrSelection::Full => 1024,
            })
            .sum::<u64>();
        assert!(allocated <= posting.resident_bytes as u64);
        assert!(posting.resident_bytes <= posting.reservation.size());
        assert_eq!(
            resources.memory_pool().reserved(),
            posting.reservation.size()
        );
        let mut bytes = Vec::new();
        posting.bitmap.serialize_into(&mut bytes).unwrap();
        let actual = RowAddrTreeMap::deserialize_from(&bytes[..]).unwrap();
        assert!(actual.into_addr_iter().eq(addresses));

        // The reservation may still have spare capacity from the dense
        // conversion. Insert new fragments until the first required increase.
        let MemoryLimit::Finite(limit) = resources.memory_pool().memory_limit() else {
            panic!("expected a finite operator limit");
        };
        let pool = resources.scratch_memory_pool();
        let _blocker = pool
            .reserve("test blocker", limit - posting.reservation.size())
            .unwrap();
        let (fragment, error) = (1000_u32..1032)
            .find_map(|fragment| {
                posting
                    .insert(u64::from(fragment) << 32)
                    .err()
                    .map(|error| (fragment, error))
            })
            .expect("new fragments must eventually exceed the reserved posting capacity");
        assert!(
            error.to_string().contains("bitmap current posting"),
            "{error}"
        );
        assert!(posting.bitmap.get(&fragment).is_none());
        assert!(!posting.containers.contains_key(&(fragment, 0)));
    }

    #[test]
    fn bitmap_posting_refuses_dense_promotion_before_insertion() {
        let resources = IndexBuildResources::try_new(
            IndexBuildOptions {
                memory_limit_bytes: Some(1 << 20),
                ..Default::default()
            },
            Arc::new(LocalSpillStore::default()),
        )
        .unwrap();
        let mut posting = Posting::new(&resources);
        for offset in 0..Posting::ARRAY_LIMIT {
            posting.insert(offset as u64).unwrap();
        }
        let MemoryLimit::Finite(limit) = resources.memory_pool().memory_limit() else {
            panic!("expected a finite operator limit");
        };
        let pool = resources.scratch_memory_pool();
        let blocker = pool
            .reserve("test blocker", limit - posting.reservation.size())
            .unwrap();
        let address = Posting::ARRAY_LIMIT as u64;
        assert!(posting.insert(address).is_err());
        assert_eq!(posting.containers[&(0, 0)], Posting::ARRAY_LIMIT);
        assert!(
            !posting
                .bitmap
                .get_fragment_bitmap(0)
                .unwrap()
                .contains(address as u32)
        );
        drop(blocker);
        posting.insert(address).unwrap();
        assert_eq!(
            posting
                .bitmap
                .get_fragment_bitmap(0)
                .unwrap()
                .statistics()
                .n_bitset_containers,
            1
        );
    }
}
