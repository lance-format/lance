// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The newest flushed generation holding each primary key, per shard, read
//! once per scan from the SSTables' PK B-trees.
//!
//! A scan arm drops a row when a newer generation of its own shard holds the
//! row's key (the base: any generation of any shard). Probing each newer
//! B-tree for every row costs rows × SSTables. This map answers a row with one
//! lookup, and all arms of a scan share it, so each SSTable's keys are
//! inserted once per query whatever the number of arms.

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::types::ByteArrayType;
use arrow_array::types::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, GenericByteArray, RecordBatch};
use arrow_schema::DataType;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::physical_plan::metrics::Count;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::btree::BTreeIndex;
use rustc_hash::FxHashMap;
use tokio::sync::OnceCell;
use uuid::Uuid;

use super::block_list::OnDiskGeneration;
use super::data_source::LsmGeneration;
use crate::dataset::mem_wal::index::PkTupleEncoder;

/// The most memory one scan's map may hold before its arms fall back to
/// probing.
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

const GENERATION_BITS: u32 = 48;
const MAX_GENERATION: u64 = (1 << GENERATION_BITS) - 1;
/// Shard bits of a key held by more than one shard.
const MANY_SHARDS: u64 = 0xFFFF;

/// The source a scan arm reads, in the map's terms.
#[derive(Clone, Copy, Debug)]
pub enum ArmKey {
    /// The base table, which any generation of any shard supersedes.
    Base,
    /// Generation `generation` of the shard in slot `shard`.
    Generation { shard: u16, generation: u64 },
}

/// The newest generation of one shard holding a key, as
/// `shard << GENERATION_BITS | generation`. A key held by several shards has
/// [`MANY_SHARDS`] there and an index into [`NewerKeys::many`] instead.
#[derive(Clone, Copy)]
struct Holder(u64);

impl Holder {
    fn single(shard: u16, generation: u64) -> Self {
        Self(((shard as u64) << GENERATION_BITS) | generation)
    }

    fn many(index: usize) -> Self {
        Self((MANY_SHARDS << GENERATION_BITS) | index as u64)
    }

    fn shard(self) -> u64 {
        self.0 >> GENERATION_BITS
    }

    fn low(self) -> u64 {
        self.0 & MAX_GENERATION
    }

    /// Record that `generation` of `shard` holds the key too.
    fn merge(&mut self, many: &mut Vec<Vec<(u16, u64)>>, shard: u16, generation: u64) {
        if self.shard() == MANY_SHARDS {
            let holders = &mut many[self.low() as usize];
            match holders.iter_mut().find(|(held, _)| *held == shard) {
                Some((_, newest)) => *newest = (*newest).max(generation),
                None => holders.push((shard, generation)),
            }
        } else if self.shard() == shard as u64 {
            if generation > self.low() {
                *self = Self::single(shard, generation);
            }
        } else {
            many.push(vec![(self.shard() as u16, self.low()), (shard, generation)]);
            *self = Self::many(many.len() - 1);
        }
    }
}

/// One row's key: the native value of an integer key column, the bytes of a
/// string or binary one, or a composite key's encoded tuple.
#[derive(Clone, Copy)]
enum KeyRef<'a> {
    Signed(i64),
    Unsigned(u64),
    Bytes(&'a [u8]),
}

enum KeyMap {
    Signed(FxHashMap<i64, Holder>),
    Unsigned(FxHashMap<u64, Holder>),
    Bytes(FxHashMap<Box<[u8]>, Holder>),
}

impl KeyMap {
    /// The map for keys of `value_type`, the B-trees' value type, or `None`
    /// when the map does not cover that type and arms keep probing.
    fn for_type(value_type: &DataType, pk_count: usize) -> Option<Self> {
        if pk_count > 1 {
            return matches!(value_type, DataType::Binary)
                .then(|| Self::Bytes(FxHashMap::default()));
        }
        match value_type {
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                Some(Self::Signed(FxHashMap::default()))
            }
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                Some(Self::Unsigned(FxHashMap::default()))
            }
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
                Some(Self::Bytes(FxHashMap::default()))
            }
            _ => None,
        }
    }

    /// Whether the key is new to the map.
    fn insert(
        &mut self,
        key: KeyRef<'_>,
        many: &mut Vec<Vec<(u16, u64)>>,
        shard: u16,
        generation: u64,
    ) -> bool {
        let holder = Holder::single(shard, generation);
        let existing = match (self, key) {
            (Self::Signed(map), KeyRef::Signed(value)) => match map.entry(value) {
                std::collections::hash_map::Entry::Occupied(entry) => Some(entry.into_mut()),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(holder);
                    None
                }
            },
            (Self::Unsigned(map), KeyRef::Unsigned(value)) => match map.entry(value) {
                std::collections::hash_map::Entry::Occupied(entry) => Some(entry.into_mut()),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(holder);
                    None
                }
            },
            (Self::Bytes(map), KeyRef::Bytes(bytes)) => {
                if map.contains_key(bytes) {
                    map.get_mut(bytes)
                } else {
                    map.insert(bytes.into(), holder);
                    None
                }
            }
            _ => unreachable!("keys are read as the map's own kind"),
        };
        match existing {
            Some(existing) => {
                existing.merge(many, shard, generation);
                false
            }
            None => true,
        }
    }

    fn get(&self, key: KeyRef<'_>) -> Option<Holder> {
        match (self, key) {
            (Self::Signed(map), KeyRef::Signed(value)) => map.get(&value).copied(),
            (Self::Unsigned(map), KeyRef::Unsigned(value)) => map.get(&value).copied(),
            (Self::Bytes(map), KeyRef::Bytes(bytes)) => map.get(bytes).copied(),
            _ => None,
        }
    }

    /// The bytes of one bucket: an entry and its control byte.
    fn entry_bytes(&self) -> usize {
        match self {
            Self::Signed(_) => size_of::<(i64, Holder)>() + 1,
            Self::Unsigned(_) => size_of::<(u64, Holder)>() + 1,
            Self::Bytes(_) => size_of::<(Box<[u8]>, Holder)>() + 1,
        }
    }

    /// The table's bytes: hashbrown keeps `capacity * 8 / 7` buckets, rounded
    /// up to a power of two.
    fn table_bytes(&self) -> usize {
        let capacity = match self {
            Self::Signed(map) => map.capacity(),
            Self::Unsigned(map) => map.capacity(),
            Self::Bytes(map) => map.capacity(),
        };
        match capacity {
            0 => 0,
            capacity => (capacity * 8 / 7).next_power_of_two() * self.entry_bytes(),
        }
    }
}

/// Calls `f` with each row's key, `None` for a null, or returns false when
/// the map does not cover the array's type.
fn for_each_key(array: &dyn Array, mut f: impl FnMut(usize, Option<KeyRef<'_>>)) -> bool {
    macro_rules! each_primitive {
        ($type:ty, $variant:ident, $native:ty) => {{
            let values = array.as_primitive::<$type>();
            for row in 0..values.len() {
                let key = values
                    .is_valid(row)
                    .then(|| KeyRef::$variant(values.value(row) as $native));
                f(row, key);
            }
        }};
    }
    fn each_bytes<T: ByteArrayType>(
        values: &GenericByteArray<T>,
        f: &mut impl FnMut(usize, Option<KeyRef<'_>>),
    ) where
        T::Native: AsRef<[u8]>,
    {
        for row in 0..values.len() {
            f(
                row,
                values
                    .is_valid(row)
                    .then(|| KeyRef::Bytes(values.value(row).as_ref())),
            );
        }
    }
    match array.data_type() {
        DataType::Int8 => each_primitive!(Int8Type, Signed, i64),
        DataType::Int16 => each_primitive!(Int16Type, Signed, i64),
        DataType::Int32 => each_primitive!(Int32Type, Signed, i64),
        DataType::Int64 => each_primitive!(Int64Type, Signed, i64),
        DataType::UInt8 => each_primitive!(UInt8Type, Unsigned, u64),
        DataType::UInt16 => each_primitive!(UInt16Type, Unsigned, u64),
        DataType::UInt32 => each_primitive!(UInt32Type, Unsigned, u64),
        DataType::UInt64 => each_primitive!(UInt64Type, Unsigned, u64),
        DataType::Utf8 => each_bytes(array.as_string::<i32>(), &mut f),
        DataType::LargeUtf8 => each_bytes(array.as_string::<i64>(), &mut f),
        DataType::Binary => each_bytes(array.as_binary::<i32>(), &mut f),
        DataType::LargeBinary => each_bytes(array.as_binary::<i64>(), &mut f),
        _ => return false,
    }
    true
}

/// Every key the scan's SSTables hold, each with the newest generation of
/// each shard that holds it.
pub struct NewerKeys {
    keys: KeyMap,
    /// The B-trees' value type, which a batch's key column must decode to.
    value_type: DataType,
    many: Vec<Vec<(u16, u64)>>,
    _reservation: MemoryReservation,
}

impl NewerKeys {
    /// Whether the map can answer for `batch`'s key columns; a batch it
    /// cannot answer for is probed instead.
    pub fn accepts(&self, batch: &RecordBatch, pk_indices: &[usize]) -> bool {
        match pk_indices {
            [index] => *batch.column(*index).data_type() == self.value_type,
            _ => PkTupleEncoder::try_new(pk_indices.iter().map(|&i| batch.column(i)).collect())
                .is_some(),
        }
    }

    /// For each row of `batch`, whether a generation newer than `arm` holds
    /// its key. The batch must be one [`Self::accepts`].
    pub fn blocked_rows(
        &self,
        batch: &RecordBatch,
        pk_indices: &[usize],
        arm: ArmKey,
    ) -> Result<Vec<bool>> {
        let mut blocked = vec![false; batch.num_rows()];
        if let [index] = pk_indices {
            let column = batch.column(*index);
            if !for_each_key(column.as_ref(), |row, key| {
                blocked[row] = key.is_some_and(|key| self.holds_newer(key, arm));
            }) {
                return Err(Error::internal(format!(
                    "key column of type {} the map cannot read",
                    column.data_type()
                )));
            }
        } else {
            let encoder =
                PkTupleEncoder::try_new(pk_indices.iter().map(|&i| batch.column(i)).collect())
                    .ok_or_else(|| Error::internal("composite key the map cannot encode"))?;
            let mut tuple = Vec::new();
            for (row, blocked) in blocked.iter_mut().enumerate() {
                encoder.encode_row(row, &mut tuple);
                *blocked = self.holds_newer(KeyRef::Bytes(&tuple), arm);
            }
        }
        Ok(blocked)
    }

    fn holds_newer(&self, key: KeyRef<'_>, arm: ArmKey) -> bool {
        let Some(holder) = self.keys.get(key) else {
            return false;
        };
        match arm {
            ArmKey::Base => true,
            ArmKey::Generation { shard, generation } if holder.shard() == MANY_SHARDS => self.many
                [holder.low() as usize]
                .iter()
                .any(|&(held, newest)| held == shard && newest > generation),
            ArmKey::Generation { shard, generation } => {
                holder.shard() == shard as u64 && holder.low() > generation
            }
        }
    }
}

/// The scan's SSTables, from which its arms build one [`NewerKeys`] the
/// first time one of them needs it.
pub struct NewerKeysSource {
    generations: Vec<OnDiskGeneration>,
    shards: HashMap<Uuid, u16>,
    pk_count: usize,
    /// An upper bound on the keys of all SSTables.
    max_keys: u64,
    /// An upper bound on the keys of the largest SSTable.
    largest_keys: u64,
    max_bytes: usize,
    /// B-tree probes the scan's arms made while the map was not built.
    probes: AtomicU64,
    built: OnceCell<Option<Arc<NewerKeys>>>,
}

impl std::fmt::Debug for NewerKeysSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NewerKeysSource")
            .field("sstables", &self.generations.len())
            .field("max_keys", &self.max_keys)
            .finish()
    }
}

impl NewerKeysSource {
    pub fn new(
        generations: Vec<OnDiskGeneration>,
        pk_count: usize,
        max_bytes: usize,
    ) -> Result<Self> {
        let mut shards = HashMap::new();
        let mut max_keys = 0u64;
        let mut largest_keys = 0u64;
        for generation in &generations {
            let next = shards.len() as u16;
            shards.entry(generation.shard_id).or_insert(next);
            if let Some(btree) = generation.index.as_any().downcast_ref::<BTreeIndex>() {
                let keys = btree.max_values()?;
                max_keys = max_keys.saturating_add(keys);
                largest_keys = largest_keys.max(keys);
            }
        }
        Ok(Self {
            generations,
            shards,
            pk_count,
            max_keys,
            largest_keys,
            max_bytes,
            probes: AtomicU64::new(0),
            built: OnceCell::new(),
        })
    }

    /// The arm reading generation `generation` of `shard_id` (`None` for the
    /// base), or `None` when no SSTable of its shard is in the map.
    pub fn arm(&self, shard_id: Option<Uuid>, generation: LsmGeneration) -> Option<ArmKey> {
        match shard_id {
            None => Some(ArmKey::Base),
            Some(shard_id) => self.shards.get(&shard_id).map(|&shard| ArmKey::Generation {
                shard,
                generation: generation.as_u64(),
            }),
        }
    }

    /// The map, once some arm has built it or found it cannot be built.
    pub fn built(&self) -> Option<Option<Arc<NewerKeys>>> {
        self.built.get().cloned()
    }

    /// Count B-tree probes an arm makes in place of the map, and say whether
    /// the scan's probes have now cost as much as building it: a probe costs
    /// several times an insert, so a quarter of the keys is break-even.
    pub fn charge_probes(&self, probes: u64) -> bool {
        let before = self.probes.fetch_add(probes, Ordering::Relaxed);
        before.saturating_add(probes) >= self.max_keys / 4
    }

    /// The map, built by the first caller. `None` when the key type is not
    /// one it covers or it outgrows its memory limit.
    pub fn get(
        self: &Arc<Self>,
        pool: Arc<dyn MemoryPool>,
        inserted: Count,
    ) -> BoxFuture<'static, Result<Option<Arc<NewerKeys>>>> {
        let source = self.clone();
        async move {
            source
                .built
                .get_or_try_init(|| source.clone().build(pool, inserted))
                .await
                .cloned()
        }
        .boxed()
    }

    fn build(
        self: Arc<Self>,
        pool: Arc<dyn MemoryPool>,
        inserted: Count,
    ) -> BoxFuture<'static, Result<Option<Arc<NewerKeys>>>> {
        async move { self.build_map(&pool, &inserted).await }.boxed()
    }

    async fn build_map(
        &self,
        pool: &Arc<dyn MemoryPool>,
        inserted: &Count,
    ) -> Result<Option<Arc<NewerKeys>>> {
        let mut value_type = None;
        for generation in &self.generations {
            let Some(btree) = generation.index.as_any().downcast_ref::<BTreeIndex>() else {
                return Ok(None);
            };
            if generation.generation.as_u64() > MAX_GENERATION
                || value_type.get_or_insert_with(|| btree.value_type().clone())
                    != btree.value_type()
            {
                return Ok(None);
            }
        }
        let Some(value_type) = value_type else {
            return Ok(None);
        };
        if self.shards.len() >= MANY_SHARDS as usize {
            return Ok(None);
        }
        let Some(keys) = KeyMap::for_type(&value_type, self.pk_count) else {
            return Ok(None);
        };
        // Memory is checked after each SSTable, so refuse up front an SSTable
        // that alone would pass the limit.
        if self.largest_keys.saturating_mul(keys.entry_bytes() as u64) > self.max_bytes as u64 {
            return Ok(None);
        }

        let reservation = MemoryConsumer::new("LSM scan newer keys").register(pool);
        let mut state = (keys, Vec::new(), 0usize);
        let loads: Vec<_> = self
            .generations
            .iter()
            .map(|generation| {
                let index = generation.index.clone();
                let shard = self.shards[&generation.shard_id];
                let generation = generation.generation.as_u64();
                async move {
                    let btree = index
                        .as_any()
                        .downcast_ref::<BTreeIndex>()
                        .expect("checked to be a B-tree above");
                    let values = btree.page_values(&NoOpMetricsCollector).await?;
                    Ok::<_, Error>((values, shard, generation))
                }
                .boxed()
            })
            .collect();
        let mut pages =
            futures::stream::iter(loads).buffer_unordered(get_num_compute_intensive_cpus());
        while let Some((values, shard, generation)) = pages.try_next().await? {
            let (keys, many, key_bytes) = state;
            let (keys, many, key_bytes, count) = spawn_cpu(move || {
                let (mut keys, mut many, mut key_bytes, mut count) = (keys, many, key_bytes, 0);
                for page in &values {
                    let covered = for_each_key(page.as_ref(), |_, key| {
                        let Some(key) = key else { return };
                        count += 1;
                        if keys.insert(key, &mut many, shard, generation)
                            && let KeyRef::Bytes(bytes) = key
                        {
                            // The boxed copy, at the allocator's 16-byte grain.
                            key_bytes += bytes.len().next_multiple_of(16);
                        }
                    });
                    if !covered {
                        return Err(Error::internal(format!(
                            "B-tree page of type {} the map cannot read",
                            page.data_type()
                        )));
                    }
                }
                Ok::<_, Error>((keys, many, key_bytes, count))
            })
            .await?;
            inserted.add(count);
            let bytes = keys.table_bytes()
                + key_bytes
                + many.capacity() * size_of::<Vec<(u16, u64)>>()
                + many
                    .iter()
                    .map(|held| held.capacity() * size_of::<(u16, u64)>())
                    .sum::<usize>();
            if bytes > self.max_bytes || reservation.try_resize(bytes).is_err() {
                return Ok(None);
            }
            state = (keys, many, key_bytes);
        }
        let (keys, many, _) = state;
        Ok(Some(Arc::new(NewerKeys {
            keys,
            value_type,
            many,
            _reservation: reservation,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::memory_pool::UnboundedMemoryPool;

    /// A key held by two shards hides a row only from an older generation of
    /// a shard that holds it, and always from the base.
    #[test]
    fn newest_generation_is_kept_per_shard() {
        let mut keys = KeyMap::Signed(FxHashMap::default());
        let mut many = Vec::new();
        for (key, shard, generation) in [(5, 0, 2), (5, 1, 7), (5, 0, 4), (5, 1, 3), (9, 1, 6)] {
            keys.insert(KeyRef::Signed(key), &mut many, shard, generation);
        }
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let newer = NewerKeys {
            keys,
            value_type: DataType::Int64,
            many,
            _reservation: MemoryConsumer::new("test").register(&pool),
        };
        let generation = |shard, generation| ArmKey::Generation { shard, generation };
        let holds = |key, arm| newer.holds_newer(KeyRef::Signed(key), arm);
        assert!(holds(5, ArmKey::Base));
        assert!(holds(5, generation(0, 3)));
        assert!(!holds(5, generation(0, 4)));
        assert!(holds(5, generation(1, 6)));
        assert!(!holds(5, generation(1, 7)));
        assert!(!holds(5, generation(2, 1)));
        assert!(holds(9, generation(1, 5)));
        assert!(!holds(9, generation(0, 1)));
        assert!(!holds(7, ArmKey::Base));
    }
}
