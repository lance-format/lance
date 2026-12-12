// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dataset API extensions for MemWAL.
//!
//! # Limitations
//!
//! A MemWAL maintains the indexes its spec names, or every index the table has
//! when it names none. The set is re-read whenever a MemTable is built, so an
//! index created later is picked up without the spec being touched. Naming one
//! that never existed is rejected; one the dataset no longer has is skipped
//! when a shard opens. The sharding spec is not replaceable, because the
//! generations already written were homed under it.
//!
//! A writer that is already open keeps the set it opened with until something
//! calls [`DatasetMemWalExt::refresh_mem_wal_index_configs`].
//!
//! A rename reaches every MemTable, flushed generation and replayed entry: each
//! is read by field id. A column used for sharding cannot be dropped. If the
//! drop commits first, MemWAL initialization checks the source field ids
//! against the latest schema and fails if any are missing.
//!
//! # Upgrading
//!
//! Generations are read by field id. Ones flushed before that carry positional
//! ids instead, which mispair against a table whose ids have gaps, and nothing
//! records which scheme a generation used. Compact generations into base before
//! upgrading. Durable WAL entries are unaffected: one without ids is matched by
//! name.
//!
//! # Known gaps
//!
//! Adding a non-nullable column is not refused, which leaves rows in older
//! generations with no value for it.
//!
//! A generation frozen before an index joined the maintained set is flushed
//! without a vector or full-text index for it. Vector search scans such a
//! generation flat; full-text search over it is index-only, so its rows do not
//! answer one until compaction folds them into the base table.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use arrow_schema::{DataType, Schema as ArrowSchema};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::{FieldId, Schema as LanceSchema};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_index::mem_wal::{
    MEM_WAL_INDEX_NAME, MemWalIndexDetails, ShardManifest, ShardingField, ShardingSpec,
};
use lance_index::metrics::NoOpMetricsCollector;
use lance_io::storage::Storage;
use tracing::warn;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::CommitBuilder;
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::mem_wal::{load_mem_wal_index_details, new_mem_wal_index_meta};

use super::index::{
    BTreeMemIndexPlugin, MemIndexRegistry, MemIndexSpec, ResolveContext, ResolvedIndex,
    unsupported_index_type, validate_index_specs,
};
use super::manifest::ShardManifestStore;
use super::nested_btree::NestedBTree;
use super::observer::WalObserver;
use super::scanner::exec::validate_pk_types;
use super::scanner::sstable_cache::open_sstable;
use super::scanner::{DatasetCache, InMemoryMemTables, ShardSnapshot, SsTableWarmer};
use super::schema_with_tombstone;
use super::util::{derived_store_params, generate_mem_wal_dir_id, mem_wal_path, sstable_uri};
use super::wal::VerifiedReplayPrefetch;
use super::write::{
    BLOB_UPLOAD_DEADLINE_KEY, BackpressureController, BudgetLease, CachedRecoveryWriterSchema,
    MAX_IN_FLIGHT_WAL_PUTS_KEY, RecoveryBudgetController, ShardWriter, WriterSchema,
    blob_table_settings, encode_millis, memtable_ref_accounted_bytes, recover_shard_read_only,
};
use super::{FreezeFence, ShardWriterConfig, WriterOptions};

/// Spec id of the sole sharding spec installed by [`InitializeMemWalBuilder`].
const SHARDING_SPEC_ID: u32 = 1;

/// Spec id used by manually managed shards, which have no sharding spec.
const MANUAL_SHARD_SPEC_ID: u32 = 0;

/// Field id, within the sharding spec, of the derived shard-routing value.
const SHARDING_FIELD_ID: &str = "bucket";

/// Result type of the derived shard-routing value.
const SHARDING_RESULT_TYPE: &str = "int32";

/// Transform name for [`InitializeMemWalBuilder::bucket_sharding`]. Matches
/// Iceberg's `bucket(col, N)` partition transform name.
const BUCKET_TRANSFORM: &str = "bucket";

/// Transform name for [`InitializeMemWalBuilder::unsharded`]: every row maps to
/// a single shard.
const UNSHARDED_TRANSFORM: &str = "unsharded";

/// Transform name for [`InitializeMemWalBuilder::identity_sharding`]: the shard
/// value is the raw value of the source column.
const IDENTITY_TRANSFORM: &str = "identity";

/// Parameter key holding the bucket count `N` on the bucket transform.
const NUM_BUCKETS_PARAM: &str = "num_buckets";

/// Inclusive upper bound for `num_buckets`. Bounds the number of distinct
/// MemWAL shards a single bucket spec can address, which caps how many shard
/// manifests the dataset has to manage.
const MAX_NUM_BUCKETS: u32 = 1024;

/// Resolve the shard identity before a dataset-level writer creates or claims
/// a manifest.
fn resolve_writer_shard_spec_id(
    details: &MemWalIndexDetails,
    configured_spec_id: u32,
) -> Result<u32> {
    match details.sharding_specs.as_slice() {
        [] if configured_spec_id == MANUAL_SHARD_SPEC_ID => Ok(MANUAL_SHARD_SPEC_ID),
        [] => Err(Error::invalid_input(format!(
            "shard_spec_id {configured_spec_id} is invalid for manual sharding; expected {MANUAL_SHARD_SPEC_ID}"
        ))),
        [spec] if configured_spec_id == MANUAL_SHARD_SPEC_ID => Ok(spec.spec_id),
        [spec] if configured_spec_id == spec.spec_id => Ok(configured_spec_id),
        [spec] => Err(Error::invalid_input(format!(
            "shard_spec_id {configured_spec_id} does not match the MemWAL index sharding spec id {}",
            spec.spec_id
        ))),
        specs => Err(Error::not_supported(format!(
            "opening a MemWAL writer requires at most one sharding spec, found {}",
            specs.len()
        ))),
    }
}

/// How writes are partitioned into MemWAL shards.
#[derive(Debug)]
enum Sharding {
    /// No sharding spec is recorded; shards are managed manually.
    Manual,
    /// A single shard; every row is routed to it.
    Unsharded,
    /// Hash-bucket a shard key into `num_buckets` shards.
    Bucket { column: String, num_buckets: u32 },
    /// Shard by the raw value of `column` (identity transform).
    Identity { column: String },
}

/// Builder for initializing MemWAL on a [`Dataset`].
///
/// Created by [`DatasetMemWalExt::initialize_mem_wal`]. Choose a sharding
/// strategy and the indexes to maintain, then call [`execute`](Self::execute).
///
/// # Example
///
/// ```ignore
/// use lance::dataset::mem_wal::DatasetMemWalExt;
///
/// dataset
///     .initialize_mem_wal()
///     .bucket_sharding("id", 16)
///     .maintained_indexes(["id_btree"])
///     .execute()
///     .await?;
/// ```
#[must_use = "InitializeMemWalBuilder does nothing unless `.execute()` is awaited"]
pub struct InitializeMemWalBuilder<'a> {
    dataset: &'a mut Dataset,
    sharding: Sharding,
    maintained_indexes: Option<Vec<String>>,
    mem_index_registry: MemIndexRegistry,
    // Keep errors per key so a later override can replace an invalid value.
    writer_config_defaults: HashMap<String, Result<String>>,
}

impl<'a> InitializeMemWalBuilder<'a> {
    fn new(dataset: &'a mut Dataset) -> Self {
        Self {
            dataset,
            sharding: Sharding::Manual,
            maintained_indexes: None,
            mem_index_registry: MemIndexRegistry::default(),
            writer_config_defaults: HashMap::new(),
        }
    }

    /// Route every row to a single MemWAL shard.
    pub fn unsharded(mut self) -> Self {
        self.sharding = Sharding::Unsharded;
        self
    }

    /// Hash-bucket `column` into `num_buckets` shards.
    ///
    /// `column` must name a scalar dataset column that can be hash-bucketed.
    /// `num_buckets` must be in `[1, 1024]`. These constraints are validated
    /// by [`execute`](Self::execute).
    pub fn bucket_sharding(mut self, column: impl Into<String>, num_buckets: u32) -> Self {
        self.sharding = Sharding::Bucket {
            column: column.into(),
            num_buckets,
        };
        self
    }

    /// Shard by the raw value of `column` (the identity transform).
    ///
    /// Each distinct value of `column` becomes its own shard; use this when the
    /// data is already partitioned by that column. For primary-key tables, the
    /// caller is responsible for ensuring every primary key maps consistently
    /// to a single value of `column`. `column` must be a scalar column that
    /// exists on the dataset; it is validated by [`execute`](Self::execute).
    pub fn identity_sharding(mut self, column: impl Into<String>) -> Self {
        self.sharding = Sharding::Identity {
            column: column.into(),
        };
        self
    }

    /// Set the base-table indexes to maintain in MemTables, replacing any
    /// previously set list.
    ///
    /// Each name must reference an existing index the MemWAL can maintain;
    /// [`execute`](Self::execute) enforces both. The primary key btree, when
    /// present, is maintained implicitly and must not be listed.
    pub fn maintained_indexes<I, S>(mut self, indexes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.maintained_indexes = Some(indexes.into_iter().map(Into::into).collect());
        self
    }

    /// Validate the maintained set against these plugins, the ones the writers
    /// will open with.
    pub fn mem_index_registry(mut self, registry: MemIndexRegistry) -> Self {
        self.mem_index_registry = registry;
        self
    }

    /// Persist only the supplied writer defaults. Later calls win per key.
    /// [`Self::execute`] rejects durations that cannot be stored exactly as
    /// whole milliseconds in a `u64`. Per-writer overrides have no such limit.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::mem_wal::{DatasetMemWalExt, WriterOptions};
    /// # async fn example(dataset: &mut Dataset) -> Result<()> {
    /// dataset.initialize_mem_wal().writer_defaults(WriterOptions {
    ///     max_memtable_rows: Some(50_000),
    ///     ..Default::default()
    /// }).execute().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn writer_defaults(mut self, options: WriterOptions) -> Self {
        options.record(&mut self.writer_config_defaults);
        self
    }

    /// Record a complete snapshot of the writer's tunable settings.
    #[deprecated(
        note = "Use writer_defaults(config.into()) for a full snapshot or pass sparse WriterOptions"
    )]
    pub fn writer_config_defaults(self, config: ShardWriterConfig) -> Self {
        self.writer_defaults(config.into())
    }

    /// How long a Blob v2 payload may stay outside the WAL; see
    /// [`ShardWriterConfig::blob_upload_deadline`]. Base-table cleanup reads it
    /// too, so it is a table setting no writer can override.
    pub fn blob_upload_deadline(mut self, deadline: Duration) -> Self {
        self.writer_config_defaults.insert(
            BLOB_UPLOAD_DEADLINE_KEY.into(),
            encode_millis(BLOB_UPLOAD_DEADLINE_KEY, deadline),
        );
        self
    }

    /// WAL PUTs each writer keeps in flight; see
    /// [`ShardWriterConfig::max_in_flight_wal_puts`]. Base-table cleanup reads
    /// it too, so it is a table setting no writer can override.
    pub fn max_in_flight_wal_puts(mut self, max_in_flight: usize) -> Self {
        self.writer_config_defaults.insert(
            MAX_IN_FLIGHT_WAL_PUTS_KEY.into(),
            Ok(max_in_flight.to_string()),
        );
        self
    }

    /// Record a single arbitrary writer-configuration default.
    ///
    /// Use this for keys not covered by
    /// [`writer_defaults`](Self::writer_defaults).
    pub fn add_writer_config_default(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.writer_config_defaults
            .insert(key.into(), Ok(value.into()));
        self
    }

    /// Initialize MemWAL on the dataset, committing the MemWAL system index.
    ///
    /// Fails if a maintained index is missing or unsupported, the sharding
    /// configuration or writer defaults are invalid, or MemWAL is already initialized.
    ///
    /// Validated against the dataset as it stands here; see the module-level
    /// limitations for changes made afterwards.
    pub async fn execute(self) -> Result<()> {
        let Self {
            dataset,
            sharding,
            maintained_indexes,
            mem_index_registry,
            writer_config_defaults,
        } = self;

        let mut writer_config_defaults = writer_config_defaults
            .into_iter()
            .map(|(key, value)| Ok((key, value?)))
            .collect::<Result<HashMap<_, _>>>()?;
        if !writer_config_defaults.is_empty() {
            writer_config_defaults
                .insert(ShardWriterConfig::DEFAULTS_VERSION_KEY.into(), "1".into());
        }

        // Resolve (and validate) the sharding choice before any I/O.
        let (sharding_specs, num_shards) = resolve_sharding(dataset, sharding)?;

        dataset.schema().verify_primary_key()?;
        // The primary key is immutable, and every LSM read and flush hashes it,
        // so an unhashable key would accept writes that then cannot be read.
        let pk_columns: Vec<String> = dataset
            .schema()
            .unenforced_primary_key()
            .iter()
            .map(|f| f.name.clone())
            .collect();
        validate_pk_types(&ArrowSchema::from(dataset.schema()), &pk_columns)?;

        let indices = dataset.load_indices().await?;
        if indices.iter().any(|idx| idx.name == MEM_WAL_INDEX_NAME) {
            return Err(Error::invalid_input(
                "MemWAL is already initialized on this dataset.",
            ));
        }

        // Gate the commit, not just a preflight a caller may skip: a set the
        // writer cannot open leaves the table unwritable.
        let mut details = MemWalIndexDetails {
            num_shards,
            sharding_specs,
            maintain_all_indexes: maintained_indexes.is_none(),
            maintained_indexes: maintained_indexes.unwrap_or_default(),
            writer_config_defaults,
            ..Default::default()
        };
        if !details.writer_config_defaults.is_empty() {
            let mut config = ShardWriterConfig::new_with_registry(Uuid::nil(), mem_index_registry);
            config.apply_table_defaults(&details.writer_config_defaults, false)?;
            config.validate()?;

            let specs =
                maintained_index_specs(dataset, &details, &config, IndexResolution::Initialize)
                    .await?;
            let schema = super::arrow_schema_with_field_ids(dataset.schema());
            WriterSchema::for_open(&schema, specs, &config)?;
        } else if !details.maintain_all_indexes {
            validate_maintained_indexes_with(
                dataset,
                &details.maintained_indexes,
                &mem_index_registry,
            )
            .await?;
        }

        details.dir_id = mint_mem_wal_dir_id(dataset).await?;
        let index_meta = new_mem_wal_index_meta(dataset.manifest.version, details)?;
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index_meta],
                removed_indices: vec![],
            },
            None,
        );

        let new_dataset = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(transaction)
            .await?;
        *dataset = new_dataset;

        Ok(())
    }
}

/// Mint a `dir_id` whose directory holds nothing yet. The id is only 32 bits,
/// and an earlier MemWAL's leftovers must never be shared with a new one.
async fn mint_mem_wal_dir_id(dataset: &Dataset) -> Result<String> {
    use futures::StreamExt;

    let store = dataset.storage(None).await?;
    let base_path = dataset.branch_location().path;
    loop {
        let dir_id = generate_mem_wal_dir_id(dataset.uri());
        let prefix = mem_wal_path(&base_path, &dir_id);
        let first = store
            .list(Some(&prefix))
            .next()
            .await
            .transpose()
            .map_err(|e| Error::io(format!("failed to list MemWAL directory {prefix}: {e}")))?;
        if first.is_none() {
            return Ok(dir_id);
        }
    }
}

/// Resolve a [`Sharding`] choice into the sharding specs and shard count to
/// persist in [`MemWalIndexDetails`].
fn resolve_sharding(dataset: &Dataset, sharding: Sharding) -> Result<(Vec<ShardingSpec>, u32)> {
    match sharding {
        Sharding::Manual => Ok((Vec::new(), 0)),
        Sharding::Unsharded => Ok((vec![unsharded_sharding_spec()], 1)),
        Sharding::Bucket {
            column,
            num_buckets,
        } => Ok((
            vec![bucket_sharding_spec(dataset, &column, num_buckets)?],
            num_buckets,
        )),
        Sharding::Identity { column } => Ok((vec![identity_sharding_spec(dataset, &column)?], 0)),
    }
}

/// Build the sharding spec for [`InitializeMemWalBuilder::unsharded`].
fn unsharded_sharding_spec() -> ShardingSpec {
    ShardingSpec {
        spec_id: SHARDING_SPEC_ID,
        fields: vec![ShardingField {
            field_id: SHARDING_FIELD_ID.to_string(),
            source_ids: Vec::new(),
            transform: Some(UNSHARDED_TRANSFORM.to_string()),
            expression: None,
            result_type: SHARDING_RESULT_TYPE.to_string(),
            parameters: HashMap::new(),
        }],
    }
}

/// Build the sharding spec for [`InitializeMemWalBuilder::bucket_sharding`].
fn bucket_sharding_spec(dataset: &Dataset, column: &str, num_buckets: u32) -> Result<ShardingSpec> {
    if num_buckets == 0 || num_buckets > MAX_NUM_BUCKETS {
        return Err(Error::invalid_input(format!(
            "bucket_sharding: num_buckets must be in [1, {}], got {}",
            MAX_NUM_BUCKETS, num_buckets
        )));
    }

    let source_field = dataset.schema().field(column).ok_or_else(|| {
        Error::invalid_input(format!(
            "bucket_sharding: column '{}' not found on the dataset",
            column
        ))
    })?;

    let data_type = source_field.data_type();
    if !is_bucket_sharding_supported_type(&data_type) {
        return Err(Error::invalid_input(format!(
            "bucket_sharding: column '{}' has type {:?}, which cannot be used as a shard key",
            column, data_type
        )));
    }

    Ok(ShardingSpec {
        spec_id: SHARDING_SPEC_ID,
        fields: vec![ShardingField {
            field_id: SHARDING_FIELD_ID.to_string(),
            source_ids: vec![source_field.id],
            transform: Some(BUCKET_TRANSFORM.to_string()),
            expression: None,
            result_type: SHARDING_RESULT_TYPE.to_string(),
            parameters: HashMap::from([(NUM_BUCKETS_PARAM.to_string(), num_buckets.to_string())]),
        }],
    })
}

/// Build the sharding spec for [`InitializeMemWalBuilder::identity_sharding`].
fn identity_sharding_spec(dataset: &Dataset, column: &str) -> Result<ShardingSpec> {
    let field = dataset.schema().field(column).ok_or_else(|| {
        Error::invalid_input(format!(
            "identity_sharding: column '{}' not found on the dataset",
            column
        ))
    })?;

    let data_type = field.data_type();
    let result_type = scalar_result_type(&data_type).ok_or_else(|| {
        Error::invalid_input(format!(
            "identity_sharding: column '{}' has type {:?}, which cannot be used as a shard key",
            column, data_type
        ))
    })?;

    Ok(ShardingSpec {
        spec_id: SHARDING_SPEC_ID,
        fields: vec![ShardingField {
            field_id: SHARDING_FIELD_ID.to_string(),
            source_ids: vec![field.id],
            transform: Some(IDENTITY_TRANSFORM.to_string()),
            expression: None,
            result_type: result_type.to_string(),
            parameters: HashMap::new(),
        }],
    })
}

fn is_bucket_sharding_supported_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Utf8
            | DataType::LargeUtf8
    )
}

/// The Arrow type name for a scalar column usable as a shard key, or `None`
/// for types that cannot be a shard key.
fn scalar_result_type(data_type: &DataType) -> Option<&'static str> {
    Some(match data_type {
        DataType::Int8 => "int8",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::UInt8 => "uint8",
        DataType::UInt16 => "uint16",
        DataType::UInt32 => "uint32",
        DataType::UInt64 => "uint64",
        DataType::Utf8 => "utf8",
        DataType::LargeUtf8 => "large_utf8",
        DataType::Boolean => "boolean",
        _ => return None,
    })
}

impl Dataset {
    /// Open a writer with per-writer options taking precedence over table
    /// defaults, then built-in values. Unversioned settings on older tables
    /// are ignored unless [`MemWalWriterBuilder::with_unversioned_defaults`]
    /// is used. No I/O occurs until `open`.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use uuid::Uuid;
    /// # async fn example(dataset: &Dataset, shard_id: Uuid) -> Result<()> {
    /// let writer = dataset.mem_wal_writer_builder(shard_id)
    ///     .with_durable_write(true)
    ///     .open().await?;
    /// writer.close().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn mem_wal_writer_builder(&self, shard_id: Uuid) -> MemWalWriterBuilder<'_> {
        MemWalWriterBuilder {
            dataset: self,
            shard_id,
            shard_spec_id: MANUAL_SHARD_SPEC_ID,
            include_unversioned: false,
            registry: None,
            index_overrides: HashMap::new(),
            warmer: None,
            observer: None,
            backpressure: None,
            replay_prefetch: None,
            options: WriterOptions::default(),
        }
    }
}

/// Configure one writer. See [`Dataset::mem_wal_writer_builder`].
#[must_use]
pub struct MemWalWriterBuilder<'a> {
    dataset: &'a Dataset,
    shard_id: Uuid,
    shard_spec_id: u32,
    include_unversioned: bool,
    registry: Option<MemIndexRegistry>,
    index_overrides: HashMap<String, Arc<dyn Any + Send + Sync>>,
    warmer: Option<Arc<dyn SsTableWarmer>>,
    observer: Option<Arc<dyn WalObserver>>,
    backpressure: Option<Arc<dyn BackpressureController>>,
    replay_prefetch: Option<VerifiedReplayPrefetch>,
    pub(super) options: WriterOptions,
}

impl MemWalWriterBuilder<'_> {
    /// Also inherit settings saved before Lance applied writer defaults.
    /// Use this when migrating a client that already honored those settings.
    /// They can disable durability.
    pub fn with_unversioned_defaults(mut self) -> Self {
        self.include_unversioned = true;
        self
    }

    /// Resolve the writer against a specific sharding spec.
    pub fn with_shard_spec_id(mut self, id: u32) -> Self {
        self.shard_spec_id = id;
        self
    }

    /// Select the plugins available to maintain this writer's indexes.
    pub fn with_mem_index_registry(mut self, registry: MemIndexRegistry) -> Self {
        self.registry = Some(registry);
        self
    }

    /// Override the table's settings for one index. Supplying both this and
    /// [`WriterOptions::hnsw_params`] for the same index on this writer is an error.
    pub fn with_index_override(
        mut self,
        index_name: impl Into<String>,
        settings: impl Any + Send + Sync,
    ) -> Self {
        self.index_overrides
            .insert(index_name.into(), Arc::new(settings));
        self
    }

    /// Warm new SSTables before commit. See [`ShardWriterConfig::warmer`].
    pub fn with_warmer(mut self, warmer: Arc<dyn SsTableWarmer>) -> Self {
        self.warmer = Some(warmer);
        self
    }

    /// Receive flush events for this writer. See [`ShardWriterConfig::observer`].
    pub fn with_observer(mut self, observer: Arc<dyn WalObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Replace the built-in admission policy. See [`ShardWriterConfig::backpressure`].
    pub fn with_backpressure(mut self, controller: Arc<dyn BackpressureController>) -> Self {
        self.backpressure = Some(controller);
        self
    }

    /// Allow startup WAL prefetch on a verified native S3 Standard storage chain.
    ///
    /// The caller must verify that the wrapper preserves ordered native pagination,
    /// ranged GET response metadata, conditional reads and streaming cancellation.
    /// This setting applies to this open only, and only when its actual backend
    /// matches `verified_storage`.
    ///
    /// The caller reserves `max_bytes` for replay workspace through writer open
    /// and accounts for recovered resident memtables separately. A budget too
    /// small for speculation keeps replay serial.
    pub fn with_verified_replay_prefetch(
        mut self,
        verified_storage: &Storage,
        max_bytes: usize,
    ) -> Self {
        self.replay_prefetch = Some(VerifiedReplayPrefetch::new(verified_storage, max_bytes));
        self
    }

    fn resolve_config(self, defaults: &HashMap<String, String>) -> Result<ShardWriterConfig> {
        let mut config = ShardWriterConfig {
            shard_spec_id: self.shard_spec_id,
            index_overrides: self.index_overrides,
            warmer: self.warmer,
            observer: self.observer,
            backpressure: self.backpressure,
            ..ShardWriterConfig::new_with_registry(self.shard_id, self.registry.unwrap_or_default())
        };
        config.apply_table_defaults(defaults, self.include_unversioned)?;
        Ok(self.options.resolve(config))
    }

    /// Estimate the resident bytes an empty active memtable would reserve for
    /// this writer configuration without claiming a shard epoch or writing to
    /// storage.
    ///
    /// Resolves persisted `writer_config_defaults`, per-writer overrides, and
    /// maintained index plugins through the same pipeline as [`Self::open`],
    /// constructing temporary empty index instances (which may read base-index
    /// metadata) and dropping them before returning. The returned figure
    /// matches `ShardWriter::memory().active_bytes()` on a freshly opened empty
    /// memtable (PK bloom filter plus resolved in-memory indexes) and excludes
    /// WAL replay data and transient allocations.
    ///
    /// Unlike [`Self::open`], this does not enforce the built-in
    /// `max_unflushed_memtable_bytes` ceiling so admission controllers and
    /// callers sizing budgets can measure the floor directly. Returns `0` in
    /// valid WAL-only mode (`enable_memtable = false` with no resolved
    /// maintained indexes), and rejects WAL-only mode with maintained indexes
    /// just like [`Self::open`].
    pub async fn estimate_empty_memtable_reserved_bytes(self) -> Result<usize> {
        let dataset = self.dataset;
        let details = require_mem_wal_details(dataset).await?;
        let config = self.resolve_config(&details.writer_config_defaults)?;
        let (config, index_specs) = prepare_shard_writer(dataset, details, config).await?;
        config.validate()?;
        let schema = super::arrow_schema_with_field_ids(dataset.schema());
        let Some(writer_schema) =
            WriterSchema::prepare_for_open(&schema, index_specs, config.enable_memtable)?
        else {
            return Ok(0);
        };
        writer_schema
            .empty_memtable_reserved_bytes(config.max_memtable_rows, config.max_memtable_batches)
    }

    /// Resolve the table defaults, sharding spec and maintained indexes
    /// against the same dataset snapshot, then open the writer.
    pub async fn open(mut self) -> Result<ShardWriter> {
        let dataset = self.dataset;
        let replay_prefetch = self.replay_prefetch.take();
        let details = require_mem_wal_details(dataset).await?;
        let config = self.resolve_config(&details.writer_config_defaults)?;
        let (config, index_specs) = prepare_shard_writer(dataset, details, config).await?;
        ShardWriter::open_with_dataset(dataset, config, index_specs, replay_prefetch).await
    }
}

async fn prepare_shard_writer(
    dataset: &Dataset,
    details: MemWalIndexDetails,
    mut config: ShardWriterConfig,
) -> Result<(ShardWriterConfig, Vec<MemIndexSpec>)> {
    config.shard_spec_id = resolve_writer_shard_spec_id(&details, config.shard_spec_id)?;
    // Cleanup takes its margin and WAL look-ahead from the table, so a writer
    // uses the table's values whatever its caller configured.
    (config.blob_upload_deadline, config.max_in_flight_wal_puts) =
        blob_table_settings(&details.writer_config_defaults)?;
    let index_specs =
        maintained_index_specs(dataset, &details, &config, IndexResolution::Open).await?;
    config.dir_id = details.dir_id;
    Ok((config, index_specs))
}

/// Which in-memory indexes read-only MemWAL recovery rebuilds on recovered memtables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadOnlyIndexMode {
    /// Rebuild the primary-key BTree index plus all table-configured maintained
    /// secondary indexes (HNSW, FTS, BTree, custom plugins). Default.
    #[default]
    Maintained,
    /// Rebuild only the primary-key BTree index, skipping `dataset.load_indices()`
    /// and all secondary maintained index specs/plugins (including
    /// `OnUnsupportedIndex::Reject` checks). Uses dynamic `BatchStore` slot
    /// growth starting at 64 slots, disables single-fragment flush dictionary
    /// rotation, and preserves exact recorded WAL generation boundaries.
    PrimaryKeyOnly,
}

/// External cooperative byte budget pluggable into [`ReadOnlyRecoveryOptions`].
pub trait RecoveryMemoryBudget: Send + Sync + std::fmt::Debug {
    /// Create a fresh zero-byte reservation bound to this budget.
    fn new_reservation(&self) -> Box<dyn RecoveryMemoryReservation>;
}

/// RAII byte reservation created by [`RecoveryMemoryBudget::new_reservation`].
///
/// Dropping a reservation releases all currently held [`Self::bytes`] back to
/// its originating budget.
pub trait RecoveryMemoryReservation: Send + Sync + std::fmt::Debug {
    /// Bytes currently held by this reservation.
    fn bytes(&self) -> usize;

    /// Non-blocking growth by `additional` bytes (`additional == 0` is a no-op).
    ///
    /// Returning `Err(err)` aborts recovery immediately and propagates `err`
    /// verbatim (preserving caller error classification such as
    /// `Error::Backpressure` vs `Error::Execution`).
    fn try_grow(&mut self, additional: usize) -> Result<()>;

    /// Release excess bytes down to `target` (no-op if `target >= self.bytes()`).
    fn shrink(&mut self, target: usize);

    /// Atomically transfer all bytes held by `other` into `self` with zero
    /// double-charging and zero release-then-reacquire window.
    ///
    /// Required method (no double-charging default): Lance only calls `absorb`
    /// with two reservations created by the same [`RecoveryMemoryBudget`]
    /// instance (e.g., merging an `OwnedSemaphorePermit` or moving an atomic
    /// count). Must be infallible so transfer cannot fail at a saturated budget.
    fn absorb(&mut self, other: Box<dyn RecoveryMemoryReservation>);

    /// Type-erased downcast hook so callers can recover their concrete
    /// reservation handle after [`ReadOnlyShardRecovery::take_memory_reservation`].
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send + Sync>;
}

/// Options controlling read-only MemWAL shard recovery.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ReadOnlyRecoveryOptions {
    /// Cooperative ceiling on MemWAL's accounted resident byte metric across a
    /// recovery call:
    /// `batch_store_slots_bytes + retained_row_bytes + index_resident_bytes + pk_bloom_filter_bytes`.
    ///
    /// **Scope & guarantees** (mirroring `ShardWriterConfig::max_unflushed_memtable_bytes`):
    /// - Every successful (`Ok`) recovery satisfies
    ///   `sum(recovery.resident_bytes()) <= max_resident_bytes` under MemWAL's
    ///   cooperative accounting metric (including `BatchStore` slot arrays for
    ///   every active and frozen generation).
    /// - Cleanly flushed shards allocate 0 bytes and succeed even when
    ///   `max_resident_bytes == Some(0)`.
    /// - Known-size structures (`BatchStore` slots, PK bloom filter, upfront
    ///   HNSW `reserved_bytes`, and post-normalization WAL `RecordBatch`
    ///   retained buffers) are admitted before allocation/storage (0 memtable
    ///   allocations when `Some(0)`).
    /// - Dynamic index growth (BTree arena chunks, `SupersededLog` chunks,
    ///   HNSW neighbor lists / sampled level variance, FTS tail postings, and
    ///   custom `MemIndexPlugin`s) allocates on the global heap without a
    ///   fallible allocator hook. Recovery serializes plugin construction and
    ///   single-batch indexing across shards under a shared gate, checks
    ///   `IndexStore::resident_bytes()` after each plugin and each batch, and
    ///   destroys the entire failed attempt (active `IndexStore`, active
    ///   `BatchStore`/bloom filter, and all frozen generations) before
    ///   releasing its budget lease or unlocking the gate.
    /// - **Exclusions (not physical RSS)**: This ceiling governs MemWAL's
    ///   cooperative accounted metric, not physical RSS. It excludes allocator
    ///   fragmentation, container/`Arc`/SkipMap headers omitted by built-in
    ///   index estimators (notably `FtsMemIndex::resident_bytes()` is an
    ///   estimated heap metric), any allocations a custom `MemIndexPlugin`
    ///   omits from `MemIndex::resident_bytes()`, and transient single-entry
    ///   WAL IPC decode/normalization buffers scoped to one entry.
    ///
    /// When `memory_budget` is `None` and this field is `None`, defaults to the
    /// resolved writer config's `max_unflushed_memtable_bytes` (default: 1 GiB).
    /// When `memory_budget` is `Some(_)`, `None` leaves the external budget as
    /// the sole byte authority, while `Some(cap)` enforces both `cap` and the
    /// external budget atomically.
    pub max_resident_bytes: Option<usize>,

    /// Maximum retries when the shard manifest or WAL writer epoch advances
    /// concurrently during read-only replay (default: 3).
    pub max_coherence_retries: usize,

    /// Registry of in-memory index plugins used to rebuild maintained indexes
    /// on recovered memtables (default: `MemIndexRegistry::default()`).
    pub mem_index_registry: MemIndexRegistry,

    /// Optional writer options overriding table `writer_config_defaults` for
    /// replay geometry (`max_memtable_size`, `max_memtable_rows`,
    /// `max_memtable_batches`, `max_unflushed_memtable_bytes`,
    /// `manifest_scan_batch_size`, `hnsw_params`, `enable_memtable`).
    /// Resolved via `WriterOptions::resolve` and validated via
    /// `ShardWriterConfig::validate` before use, so invalid values return
    /// `Error::InvalidInput` rather than panicking.
    pub writer_options: Option<WriterOptions>,

    /// Which in-memory indexes to rebuild during read-only recovery
    /// (default: [`ReadOnlyIndexMode::Maintained`]).
    pub index_mode: ReadOnlyIndexMode,

    /// Optional external cooperative byte budget for pre-allocation admission
    /// and persistent post-recovery lease ownership.
    ///
    /// Currently requires [`ReadOnlyIndexMode::PrimaryKeyOnly`]: combining
    /// [`ReadOnlyIndexMode::Maintained`] with `memory_budget: Some(_)` returns
    /// `Error::InvalidInput` immediately before any storage I/O or reservation
    /// growth, because secondary indexes (`FTS`, `HNSW`, `BTree`) perform
    /// post-allocation cooperative accounting rather than pre-allocation
    /// admission.
    pub memory_budget: Option<Arc<dyn RecoveryMemoryBudget>>,
}

impl Default for ReadOnlyRecoveryOptions {
    fn default() -> Self {
        Self {
            max_resident_bytes: None,
            max_coherence_retries: 3,
            mem_index_registry: MemIndexRegistry::default(),
            writer_options: None,
            index_mode: ReadOnlyIndexMode::Maintained,
            memory_budget: None,
        }
    }
}

impl ReadOnlyRecoveryOptions {
    /// Override the cooperative accounted resident byte ceiling for recovery.
    pub fn with_max_resident_bytes(mut self, bytes: usize) -> Self {
        self.max_resident_bytes = Some(bytes);
        self
    }

    /// Override the maximum coherence retry count on concurrent flush/takeover.
    pub fn with_max_coherence_retries(mut self, retries: usize) -> Self {
        self.max_coherence_retries = retries;
        self
    }

    /// Supply the in-memory index plugin registry used to rebuild maintained indexes.
    pub fn with_mem_index_registry(mut self, registry: MemIndexRegistry) -> Self {
        self.mem_index_registry = registry;
        self
    }

    /// Supply writer options overriding persisted table `writer_config_defaults`.
    pub fn with_writer_options(mut self, options: WriterOptions) -> Self {
        self.writer_options = Some(options);
        self
    }

    /// Select which in-memory indexes to rebuild during read-only recovery.
    pub fn with_index_mode(mut self, mode: ReadOnlyIndexMode) -> Self {
        self.index_mode = mode;
        self
    }

    /// Plug in an external cooperative memory budget for pre-allocation
    /// admission and persistent post-recovery lease ownership.
    ///
    /// Requires [`ReadOnlyIndexMode::PrimaryKeyOnly`]; pairing this with
    /// [`ReadOnlyIndexMode::Maintained`] is rejected immediately with
    /// `Error::InvalidInput`.
    pub fn with_memory_budget(mut self, budget: Arc<dyn RecoveryMemoryBudget>) -> Self {
        self.memory_budget = Some(budget);
        self
    }
}

#[derive(Clone)]
pub(super) enum MemoryReservationState {
    Internal,
    External(Arc<Box<dyn RecoveryMemoryReservation>>),
    Extracted,
}

/// Result of read-only recovery for a single MemWAL shard.
#[derive(Clone)]
#[non_exhaustive]
pub struct ReadOnlyShardRecovery {
    /// Latest coherent shard manifest (raw, not pre-pruned by compaction
    /// watermark, so callers can apply query-specific index catch-up watermarks).
    pub manifest: ShardManifest,

    /// Reconstructed in-memory memtables (active + frozen generations) for any
    /// unflushed WAL tail past `manifest.replay_after_wal_entry_position`.
    /// `None` when the shard has no unflushed rows past the manifest cursor.
    ///
    /// **Drop order invariant**: declared strictly BEFORE `memory_reservation`
    /// so when the last clone drops, all `BatchStore` and `IndexStore` Arcs
    /// drop before permits return to [`RecoveryMemoryBudget`]. Because this
    /// field is `pub` for scanner interop, callers must not retain external
    /// clones of `in_memory.active` / `in_memory.frozen` past the lifetime of
    /// this `ReadOnlyShardRecovery` (or an extracted reservation).
    pub in_memory: Option<InMemoryMemTables>,

    /// First contiguous WAL entry position not observed in this coherent
    /// snapshot (`manifest.replay_after_wal_entry_position + 1` when no
    /// post-manifest entries exist, or one past the highest contiguous entry
    /// scanned — including empty fence sentinels, already-flushed generations,
    /// and skipped pipelined orphans).
    ///
    /// **Cache-freshness contract**: `HEAD(wal/<next_wal_position>) == NotFound`
    /// alone does NOT close the flush + WAL GC race. Callers caching read-only
    /// views MUST: (1) check `(manifest.version, manifest.writer_epoch)` matches
    /// the cached manifest, (2) verify `HEAD(wal/<next_wal_position>) == NotFound`,
    /// and (3) re-read the latest shard manifest AFTER `NotFound` to confirm
    /// `(version, writer_epoch)` is still unchanged.
    pub next_wal_position: u64,

    /// Live external budget reservation backing `in_memory`, when recovered
    /// with [`ReadOnlyRecoveryOptions::memory_budget`].
    pub(super) memory_reservation: MemoryReservationState,
}

impl ReadOnlyShardRecovery {
    /// Total cooperative accounted resident bytes across reconstructed active
    /// and frozen memtables:
    /// `sum(m.resident_bytes() + BatchStore::slots_bytes(m.batch_store.capacity()))`
    /// (0 when `in_memory` is `None`). Matches the exact metric charged against
    /// [`ReadOnlyRecoveryOptions::max_resident_bytes`] when no external
    /// [`RecoveryMemoryBudget`] is configured.
    pub fn resident_bytes(&self) -> usize {
        let Some(in_memory) = &self.in_memory else {
            return 0;
        };
        let mut total = memtable_ref_accounted_bytes(&in_memory.active);
        for frozen in &in_memory.frozen {
            total = total.saturating_add(memtable_ref_accounted_bytes(frozen));
        }
        total
    }

    /// Bytes currently charged on the live external [`RecoveryMemoryReservation`]
    /// backing this recovery (including Arrow array objects, 64-byte aligned
    /// buffer owners, column vectors, `FxHashSet` backing, and retained schemas),
    /// or [`Self::resident_bytes`] when recovered with the default internal
    /// budget (`0` after [`Self::take_memory_reservation`] extracted the
    /// external reservation).
    pub fn charged_bytes(&self) -> usize {
        match &self.memory_reservation {
            MemoryReservationState::External(reservation) => reservation.bytes(),
            MemoryReservationState::Internal => self.resident_bytes(),
            MemoryReservationState::Extracted => 0,
        }
    }

    /// Extract the live external [`RecoveryMemoryReservation`] backing `self.in_memory`.
    ///
    /// - Returns `Ok(None)` for clean shards (`in_memory.is_none()`), recoveries
    ///   run with the default internal budget (`memory_budget: None`), or after a
    ///   prior successful extraction.
    /// - Returns `Ok(Some(res))` when this `ReadOnlyShardRecovery` is the unique
    ///   owner (`Arc::strong_count == 1`). From that point on, the caller owns
    ///   drop-order safety and MUST drop `in_memory` (and any cloned
    ///   `InMemoryMemTableRef` handles derived from it) before dropping `res`.
    /// - Returns `Err(Error::InvalidInput)` without detaching the reservation if
    ///   other clones of this `ReadOnlyShardRecovery` still exist, preventing
    ///   sibling clones' memtables from becoming uncharged.
    pub fn take_memory_reservation(
        &mut self,
    ) -> Result<Option<Box<dyn RecoveryMemoryReservation>>> {
        let prev = std::mem::replace(
            &mut self.memory_reservation,
            MemoryReservationState::Extracted,
        );
        match prev {
            MemoryReservationState::External(arc) => match Arc::try_unwrap(arc) {
                Ok(reservation) => Ok(Some(reservation)),
                Err(arc) => {
                    self.memory_reservation = MemoryReservationState::External(arc);
                    Err(Error::invalid_input(
                        "cannot extract memory_reservation while sibling clones of \
                         ReadOnlyShardRecovery still exist",
                    ))
                }
            },
            MemoryReservationState::Internal => {
                self.memory_reservation = MemoryReservationState::Internal;
                Ok(None)
            }
            MemoryReservationState::Extracted => Ok(None),
        }
    }
}

fn validate_read_only_recovery_options(options: &ReadOnlyRecoveryOptions) -> Result<()> {
    if options.index_mode == ReadOnlyIndexMode::Maintained && options.memory_budget.is_some() {
        return Err(Error::invalid_input(
            "ReadOnlyRecoveryOptions::memory_budget requires ReadOnlyIndexMode::PrimaryKeyOnly; \
             maintained secondary indexes do not support pre-allocation external budget admission",
        ));
    }
    Ok(())
}

fn resolve_read_only_recovery_config(
    details: &MemWalIndexDetails,
    options: &ReadOnlyRecoveryOptions,
) -> Result<(ShardWriterConfig, Option<usize>)> {
    let mut config =
        ShardWriterConfig::new_with_registry(Uuid::nil(), options.mem_index_registry.clone());
    config.apply_table_defaults(&details.writer_config_defaults, false)?;
    if let Some(writer_options) = options.writer_options.clone() {
        config = writer_options.resolve(config);
    }
    config.validate()?;
    if !config.enable_memtable {
        return Err(Error::invalid_input(
            "read-only MemWAL recovery requires enable_memtable = true; \
             WAL-only shards do not reconstruct in-memory memtables",
        ));
    }
    let local_limit = if options.memory_budget.is_some() {
        options.max_resident_bytes
    } else {
        Some(
            options
                .max_resident_bytes
                .unwrap_or(config.max_unflushed_memtable_bytes),
        )
    };
    Ok((config, local_limit))
}

pub(super) async fn load_recovery_writer_schema(
    dataset: &Dataset,
    details: &MemWalIndexDetails,
    config: &ShardWriterConfig,
    index_mode: ReadOnlyIndexMode,
) -> Result<Arc<WriterSchema>> {
    let index_specs = match index_mode {
        ReadOnlyIndexMode::Maintained => {
            maintained_index_specs(dataset, details, config, IndexResolution::Open).await?
        }
        ReadOnlyIndexMode::PrimaryKeyOnly => Vec::new(),
    };
    let schema = super::arrow_schema_with_field_ids(dataset.schema());
    Ok(Arc::new(WriterSchema::try_new(&schema, index_specs)?))
}

/// Extension trait for Dataset to support MemWAL operations.
#[async_trait]
pub trait DatasetMemWalExt {
    /// Begin initializing MemWAL on this dataset.
    ///
    /// Returns an [`InitializeMemWalBuilder`]; configure the sharding strategy
    /// and maintained indexes, then call [`InitializeMemWalBuilder::execute`].
    fn initialize_mem_wal(&mut self) -> InitializeMemWalBuilder<'_>;

    /// Return the MemWAL index details for this dataset, if MemWAL is initialized.
    async fn mem_wal_index_details(&self) -> Result<Option<MemWalIndexDetails>> {
        Ok(None)
    }

    /// Replace the set of base-table indexes the MemTables maintain, and only
    /// that: everything else the MemWAL index carries is preserved. The
    /// sharding spec is not changeable, because the generations already written
    /// were homed under it and nothing re-homes them.
    ///
    /// A named set is validated against the table before the commit. It takes
    /// effect for MemTables built after it; a writer already open picks it up
    /// through [`Self::refresh_mem_wal_index_configs`].
    ///
    /// An existing MemWAL on data file versions 2.1 through 2.3 can name one
    /// plain BTree on a primitive Struct leaf. The base-inclusive LSM scan uses
    /// the leaf's logical NULLs, including NULL parents. Writers that may open
    /// the same shard must support this selector before it is installed.
    async fn update_mem_wal_maintained_indexes(
        &mut self,
        indexes: Option<Vec<String>>,
    ) -> Result<()> {
        self.update_mem_wal_maintained_indexes_with(indexes, &MemIndexRegistry::default())
            .await
    }

    /// As [`Self::update_mem_wal_maintained_indexes`], validating a named set
    /// against `registry`: the plugins the writers will be opened with.
    async fn update_mem_wal_maintained_indexes_with(
        &mut self,
        _indexes: Option<Vec<String>>,
        _registry: &MemIndexRegistry,
    ) -> Result<()> {
        Err(Error::not_supported(
            "update_mem_wal_maintained_indexes on this dataset type",
        ))
    }

    /// List current MemWAL shard IDs from object storage directory listing.
    async fn list_mem_wal_latest_shard_ids(&self) -> Result<Vec<Uuid>> {
        Ok(Vec::new())
    }

    /// The flushed state of every MemWAL shard, read from each shard's latest
    /// manifest, for a reader that has only this dataset.
    ///
    /// Each snapshot lists the shard's SSTables except those this version of
    /// the dataset records as compacted into the base table, so passing the
    /// result with this dataset to [`LsmScanner::new`](super::LsmScanner::new)
    /// reads the base table plus every flushed row once. Rows still in a
    /// writer's MemTable or WAL are not included. A shard directory with no
    /// manifest yet is skipped. Empty when MemWAL is not initialized.
    ///
    /// The manifests are read when this is called: SSTables flushed later are
    /// not seen, and compaction that commits later may garbage-collect an
    /// SSTable listed here.
    async fn mem_wal_shard_snapshots(&self) -> Result<Vec<ShardSnapshot>> {
        Ok(Vec::new())
    }

    /// The flushed state of one MemWAL shard, as [`Self::mem_wal_shard_snapshots`]
    /// reports it, read from that shard's latest manifest alone.
    ///
    /// The snapshot lists the shard's published SSTables except those this
    /// version of the dataset records as compacted into the base table, so
    /// `sstables.len()` is the number of SSTables a merge of this shard still
    /// has to fold in. Rows in a writer's MemTable or WAL are not included.
    /// Reads the requested shard's latest manifest without listing the table's
    /// shards or reading another shard's manifest.
    ///
    /// The shard manifest is read when this is called, but the compaction
    /// progress is this dataset handle's version, so a handle from before a
    /// compaction still lists the SSTables it retired. Refresh the dataset
    /// before this call when the decision needs the latest committed
    /// compaction progress.
    ///
    /// Returns `None` when the shard has no manifest: it was never claimed, its
    /// directory holds no manifest yet, or MemWAL is not initialized on this
    /// dataset. A shard whose SSTables are all compacted, or that has flushed
    /// none, is `Some` with no SSTables. A manifest that cannot be read or
    /// decoded is an error, never a missing or empty shard.
    ///
    /// The default implementation returns [`Error::NotSupported`], so a
    /// dataset type that does not override this method is not mistaken for a
    /// shard with nothing to merge.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::Result;
    /// # use lance::dataset::mem_wal::DatasetMemWalExt;
    /// # use uuid::Uuid;
    /// # async fn merge_is_due(
    /// #     dataset: &lance::Dataset,
    /// #     shard_id: Uuid,
    /// #     threshold: usize,
    /// # ) -> Result<bool> {
    /// let unmerged = dataset
    ///     .mem_wal_shard_snapshot(shard_id)
    ///     .await?
    ///     .map_or(0, |snapshot| snapshot.sstables.len());
    /// Ok(unmerged >= threshold)
    /// # }
    /// ```
    async fn mem_wal_shard_snapshot(&self, _shard_id: Uuid) -> Result<Option<ShardSnapshot>> {
        Err(Error::not_supported(
            "mem_wal_shard_snapshot on this dataset type",
        ))
    }

    /// Recover a single MemWAL shard strictly read-only, returning its latest
    /// coherent [`ShardManifest`] together with reconstructed in-memory
    /// memtables for any durable unflushed WAL tail.
    ///
    /// Performs zero writes, claims no writer epoch, writes no fence sentinel,
    /// and never fences live peer writers. Returns `Ok(None)` if MemWAL is not
    /// initialized on this dataset or the shard has no manifest yet.
    ///
    /// The default implementation returns [`Error::NotSupported`].
    async fn recover_mem_wal_shard_read_only(
        &self,
        _shard_id: Uuid,
        _options: ReadOnlyRecoveryOptions,
    ) -> Result<Option<ReadOnlyShardRecovery>> {
        Err(Error::not_supported(
            "recover_mem_wal_shard_read_only on this dataset type",
        ))
    }

    /// Recover multiple MemWAL shards strictly read-only under one shared
    /// cooperative memory ceiling (`options.max_resident_bytes`).
    ///
    /// Shards with no manifest yet are omitted. Returns an empty `Vec` if
    /// MemWAL is not initialized on this dataset or `shard_ids` is empty.
    ///
    /// The default implementation returns [`Error::NotSupported`].
    async fn recover_mem_wal_shards_read_only(
        &self,
        _shard_ids: &[Uuid],
        _options: ReadOnlyRecoveryOptions,
    ) -> Result<Vec<ReadOnlyShardRecovery>> {
        Err(Error::not_supported(
            "recover_mem_wal_shards_read_only on this dataset type",
        ))
    }

    /// Prewarm the SSTables of the given MemWAL shards into this
    /// dataset's session caches.
    ///
    /// For every SSTable in `snapshots`, opens the generation's
    /// on-disk dataset (populating the session's metadata/index caches, and the
    /// optional `cache` of opened `Arc<Dataset>`s) and prewarms each of its
    /// indexes. Opens run concurrently.
    ///
    /// The caller chooses how to enumerate the shards — list the `_mem_wal`
    /// directory (e.g. [`Self::list_mem_wal_latest_shard_ids`] then read each
    /// shard manifest), or read the MemWAL index shard snapshots — and passes
    /// the resulting [`ShardSnapshot`]s here. Prewarming is purely a cache
    /// optimization; correctness never depends on it, so passing a generation
    /// that has since been retired is harmless.
    async fn prewarm_mem_wal(
        &self,
        _snapshots: &[ShardSnapshot],
        _cache: Option<&Arc<dyn DatasetCache>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Get a ShardWriter for the specified shard.
    ///
    /// Uses the supplied configuration in full, including its built-in defaults.
    /// To inherit table settings, use [`Dataset::mem_wal_writer_builder`].
    ///
    /// Automatically loads index configurations from the MemWalIndex
    /// and creates the appropriate in-memory indexes.
    /// The default `config.shard_spec_id` is resolved to the index's sole
    /// automatic sharding spec; an explicit id must match it. A manually
    /// sharded index accepts only id `0`.
    ///
    /// A writer with a memtable is refused with an invalid-input error while
    /// `LANCE_MEMORY_OBSERVE` holds a value other than a boolean.
    #[deprecated(note = "Use Dataset::mem_wal_writer_builder(shard_id) and set explicit overrides")]
    async fn mem_wal_writer(
        &self,
        shard_id: Uuid,
        config: ShardWriterConfig,
    ) -> Result<ShardWriter>;

    /// Re-resolve the maintained set from this dataset and install it on
    /// `writer`, freezing so the next MemTable carries it.
    ///
    /// This is how a change reaches a writer that is already open: a replaced
    /// `maintained_indexes`, or, for a table that maintains all of them, an
    /// index created since the writer opened. Read the dataset at the version to
    /// up -- a stale handle resolves the set it was already holding.
    ///
    /// `Ok(None)` when the set is unchanged, which is every tick that finds
    /// nothing new.
    async fn refresh_mem_wal_index_configs(
        &self,
        writer: &ShardWriter,
    ) -> Result<Option<FreezeFence>>;
}

/// Prewarm every index of `dataset` into its session caches. A no-op when the
/// dataset has no indexes; duplicate index names are warmed once.
async fn prewarm_all_indexes(dataset: &Dataset) -> Result<()> {
    let indices = dataset.load_indices().await?;
    let mut seen = std::collections::HashSet::new();
    for index in indices.iter() {
        if seen.insert(index.name.as_str()) {
            dataset.prewarm_index(&index.name).await?;
        }
    }
    Ok(())
}

#[async_trait]
impl DatasetMemWalExt for Dataset {
    fn initialize_mem_wal(&mut self) -> InitializeMemWalBuilder<'_> {
        InitializeMemWalBuilder::new(self)
    }

    async fn mem_wal_index_details(&self) -> Result<Option<MemWalIndexDetails>> {
        // Stored list, not the derived listing: a history this writer cannot decode must
        // not block add_columns.
        let Some(index_meta) = crate::index::loading::load_all_indices(self)
            .await?
            .iter()
            .find(|idx| idx.name == MEM_WAL_INDEX_NAME)
            .cloned()
        else {
            return Ok(None);
        };

        load_mem_wal_index_details(index_meta).map(Some)
    }

    async fn update_mem_wal_maintained_indexes_with(
        &mut self,
        indexes: Option<Vec<String>>,
        registry: &MemIndexRegistry,
    ) -> Result<()> {
        let Some(existing_meta) = self.load_index_by_name(MEM_WAL_INDEX_NAME).await? else {
            return Err(Error::invalid_input(
                "MemWAL is not initialized on this dataset.",
            ));
        };
        let details = load_mem_wal_index_details(existing_meta.clone())?;
        let maintain_all_indexes = indexes.is_none();
        let indexes = indexes.unwrap_or_default();
        if details.maintain_all_indexes == maintain_all_indexes
            && details.maintained_indexes == indexes
        {
            return Ok(());
        }

        if !maintain_all_indexes {
            validate_named_indexes(self, &indexes, registry, IndexResolution::Update).await?;
        }

        let details = MemWalIndexDetails {
            maintained_indexes: indexes,
            maintain_all_indexes,
            ..details
        };
        let index_meta = new_mem_wal_index_meta(self.manifest.version, details)?;
        let transaction = Transaction::new(
            self.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![index_meta],
                removed_indices: vec![existing_meta],
            },
            None,
        );

        let new_dataset = CommitBuilder::new(Arc::new(self.clone()))
            .execute(transaction)
            .await?;
        *self = new_dataset;

        Ok(())
    }

    async fn list_mem_wal_latest_shard_ids(&self) -> Result<Vec<Uuid>> {
        // Only the directory the index names: another MemWAL's leftovers may
        // sit beside it until GC removes them.
        let Some(details) = self.mem_wal_index_details().await? else {
            return Ok(Vec::new());
        };
        let prefix = mem_wal_path(&self.branch_location().path, &details.dir_id);
        let storage = self.storage(None).await?;
        let list_result = storage
            .list_with_delimiter(Some(&prefix))
            .await
            .map_err(|e| {
                Error::io(format!(
                    "failed to list MemWAL shard directories at {}: {}",
                    prefix, e
                ))
            })?;
        let mut ids = Vec::new();
        for shard_prefix in list_result.common_prefixes {
            if let Some(name) = shard_prefix.filename()
                && let Ok(shard_id) = Uuid::parse_str(name)
            {
                ids.push(shard_id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    async fn mem_wal_shard_snapshots(&self) -> Result<Vec<ShardSnapshot>> {
        let Some(details) = self.mem_wal_index_details().await? else {
            return Ok(Vec::new());
        };
        let shard_ids = self.list_mem_wal_latest_shard_ids().await?;
        let storage = self.storage(None).await?;
        let base_path = self.branch_location().path;
        let manifest_scan_batch_size = ShardWriterConfig::default().manifest_scan_batch_size;
        let manifests: Vec<Option<ShardManifest>> = stream::iter(shard_ids)
            .map(|shard_id| {
                let store = ShardManifestStore::new(
                    storage.clone(),
                    &base_path,
                    &details.dir_id,
                    shard_id,
                    manifest_scan_batch_size,
                );
                async move { store.latest().await }
            })
            .buffered(storage.io_parallelism())
            .try_collect()
            .await?;
        Ok(manifests
            .into_iter()
            .flatten()
            .map(|manifest| snapshot_less_compacted(&details, manifest))
            .collect())
    }

    async fn mem_wal_shard_snapshot(&self, shard_id: Uuid) -> Result<Option<ShardSnapshot>> {
        let Some(details) = self.mem_wal_index_details().await? else {
            return Ok(None);
        };
        let storage = self.storage(None).await?;
        let store = ShardManifestStore::new(
            storage,
            &self.branch_location().path,
            &details.dir_id,
            shard_id,
            ShardWriterConfig::default().manifest_scan_batch_size,
        );
        let manifest = store.latest().await?;
        Ok(manifest.map(|manifest| snapshot_less_compacted(&details, manifest)))
    }

    async fn recover_mem_wal_shard_read_only(
        &self,
        shard_id: Uuid,
        options: ReadOnlyRecoveryOptions,
    ) -> Result<Option<ReadOnlyShardRecovery>> {
        validate_read_only_recovery_options(&options)?;
        let Some(details) = self.mem_wal_index_details().await? else {
            return Ok(None);
        };
        let (config, local_limit) = resolve_read_only_recovery_config(&details, &options)?;
        let storage = self.storage(None).await?;
        let base_path = self.branch_location().path;
        let budget = RecoveryBudgetController::new(local_limit, options.memory_budget);
        let schema_cell: tokio::sync::OnceCell<CachedRecoveryWriterSchema> =
            tokio::sync::OnceCell::new();
        let recovered = recover_shard_read_only(
            self,
            &details,
            storage,
            base_path,
            shard_id,
            &config,
            options.index_mode,
            options.max_coherence_retries,
            budget,
            &schema_cell,
        )
        .await?;
        Ok(recovered.map(|(recovery, _lease)| recovery))
    }

    async fn recover_mem_wal_shards_read_only(
        &self,
        shard_ids: &[Uuid],
        options: ReadOnlyRecoveryOptions,
    ) -> Result<Vec<ReadOnlyShardRecovery>> {
        validate_read_only_recovery_options(&options)?;
        let Some(details) = self.mem_wal_index_details().await? else {
            return Ok(Vec::new());
        };
        let (config, local_limit) = resolve_read_only_recovery_config(&details, &options)?;
        if shard_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut seen = std::collections::HashSet::with_capacity(shard_ids.len());
        let unique_shard_ids: Vec<Uuid> = shard_ids
            .iter()
            .copied()
            .filter(|id| seen.insert(*id))
            .collect();

        let storage = self.storage(None).await?;
        let base_path = self.branch_location().path;
        let budget = RecoveryBudgetController::new(local_limit, options.memory_budget);
        let schema_cell: tokio::sync::OnceCell<CachedRecoveryWriterSchema> =
            tokio::sync::OnceCell::new();
        let parallelism = storage.io_parallelism();

        // Keep every completed shard's `BudgetLease` alive inside the collected
        // `Vec` until all shards finish so concurrent siblings observe the true
        // aggregate footprint across the entire call.
        let results: Vec<Option<(ReadOnlyShardRecovery, BudgetLease)>> =
            stream::iter(unique_shard_ids)
                .map(|shard_id| {
                    let storage = storage.clone();
                    let base_path = base_path.clone();
                    let details = &details;
                    let config = &config;
                    let budget = Arc::clone(&budget);
                    let schema_cell = &schema_cell;
                    let index_mode = options.index_mode;
                    async move {
                        recover_shard_read_only(
                            self,
                            details,
                            storage,
                            base_path,
                            shard_id,
                            config,
                            index_mode,
                            options.max_coherence_retries,
                            budget,
                            schema_cell,
                        )
                        .await
                    }
                })
                .buffered(parallelism)
                .try_collect()
                .await?;

        Ok(results
            .into_iter()
            .flatten()
            .map(|(recovery, _lease)| recovery)
            .collect())
    }

    async fn prewarm_mem_wal(
        &self,
        snapshots: &[ShardSnapshot],
        cache: Option<&Arc<dyn DatasetCache>>,
    ) -> Result<()> {
        let session = self.session();
        // Every open below targets a generation URI, never the base's own.
        let store_params = self.store_params().map(derived_store_params);
        // Resolve SSTable paths exactly as the LSM collector does, so the
        // session/cache entries we warm key-match the paths later lookups open.
        let dir_id = self
            .mem_wal_index_details()
            .await?
            .map(|details| details.dir_id)
            .unwrap_or_default();
        let base_path = self.uri().trim_end_matches('/').to_string();
        let opens = snapshots
            .iter()
            .flat_map(|snapshot| {
                let shard_id = snapshot.shard_id;
                let base_path = &base_path;
                let dir_id = &dir_id;
                let session = &session;
                let store_params = &store_params;
                snapshot.sstables.iter().map(move |sstable| {
                    let path = sstable_uri(base_path, dir_id, &shard_id, &sstable.path);
                    async move {
                        let dataset =
                            open_sstable(&path, Some(session), store_params.as_ref(), cache, None)
                                .await?;
                        prewarm_all_indexes(&dataset).await
                    }
                })
            })
            .collect::<Vec<_>>();
        futures::future::try_join_all(opens).await?;
        Ok(())
    }

    async fn mem_wal_writer(
        &self,
        shard_id: Uuid,
        mut config: ShardWriterConfig,
    ) -> Result<ShardWriter> {
        let details = require_mem_wal_details(self).await?;
        config.shard_id = shard_id;
        let (config, index_specs) = prepare_shard_writer(self, details, config).await?;
        ShardWriter::open_with_dataset(self, config, index_specs, None).await
    }

    async fn refresh_mem_wal_index_configs(
        &self,
        writer: &ShardWriter,
    ) -> Result<Option<FreezeFence>> {
        let details = require_mem_wal_details(self).await?;
        let index_specs =
            maintained_index_specs(self, &details, writer.config(), IndexResolution::Open).await?;
        writer.replace_index_configs(index_specs).await
    }
}

/// Whether an index kind this writer cannot mirror is fatal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OnUnsupportedIndex {
    /// The caller named this index, so refusing is the only honest answer: it
    /// asked for something the fresh tier cannot give it.
    Reject,
    /// The set is "every index on the table", so this one arrived by existing.
    /// Skipping keeps the table writable when a kind the writer cannot mirror
    /// is introduced.
    Skip,
}

impl ShardWriter {
    /// Moves this writer onto `dataset`'s current schema and maintained indexes.
    ///
    /// Pass the base table as read after the schema change. Returns `Ok(None)`
    /// when the writer is already up to date.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::mem_wal::ShardWriter;
    /// # async fn doc(writer: &ShardWriter, dataset: &Dataset) -> Result<()> {
    /// writer.evolve_to(dataset).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn evolve_to(&self, dataset: &Dataset) -> Result<Option<FreezeFence>> {
        let details = require_mem_wal_details(dataset).await?;
        let index_specs =
            maintained_index_specs(dataset, &details, self.config(), IndexResolution::Open).await?;
        self.evolve_schema(
            Arc::new(super::arrow_schema_with_field_ids(dataset.schema())),
            index_specs,
        )
        .await
    }
}

/// When the maintained set is resolved. Only an already installed set can
/// reference a dropped index, and nested BTrees can only join via an update.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexResolution {
    Initialize,
    Update,
    Open,
}

/// `manifest` as a reader sees its shard: the manifest's SSTables less those
/// `details` records as compacted into the base table.
///
/// The first `compacted_sstables` entry for the shard wins, as in
/// `MemWalIndex::compacted_generation_for_shard`. Both dataset-level reads of
/// a shard's flushed state, [`DatasetMemWalExt::mem_wal_shard_snapshots`] and
/// [`DatasetMemWalExt::mem_wal_shard_snapshot`], go through here, so they
/// agree on which SSTables a merge still owes.
fn snapshot_less_compacted(details: &MemWalIndexDetails, manifest: ShardManifest) -> ShardSnapshot {
    let compacted = details
        .compacted_sstables
        .iter()
        .find(|sstable| sstable.shard_id == manifest.shard_id)
        .map(|sstable| sstable.generation);
    let mut snapshot = ShardSnapshot::from(manifest);
    if let Some(compacted) = compacted {
        snapshot
            .sstables
            .retain(|sstable| sstable.generation > compacted);
    }
    snapshot
}

/// Loads the MemWAL index details, failing if MemWAL is not initialized.
async fn require_mem_wal_details(dataset: &Dataset) -> Result<MemWalIndexDetails> {
    let index = dataset
        .open_mem_wal_index(&NoOpMetricsCollector)
        .await?
        .ok_or_else(|| {
            Error::invalid_input(
                "MemWAL is not initialized on this dataset. Call initialize_mem_wal() first.",
            )
        })?;
    Ok(index.details.clone())
}

/// The index specs a writer on `dataset` maintains, built with the writer's
/// own plugins and settings.
///
/// Every path that gives a writer its indexes uses this, so they all agree.
async fn maintained_index_specs(
    dataset: &Dataset,
    details: &MemWalIndexDetails,
    config: &ShardWriterConfig,
    resolution: IndexResolution,
) -> Result<Vec<MemIndexSpec>> {
    let (index_names, on_unsupported) = resolve_maintained_indexes(dataset, details).await?;
    build_index_specs(
        dataset,
        &index_names,
        &writer_overrides(config)?,
        &config.mem_index_registry,
        resolution,
        on_unsupported,
    )
    .await
}

/// The indexes a MemTable should carry, and how to treat one this writer cannot
/// mirror.
///
/// `maintain_all_indexes` resolves against the table's indexes every time this
/// runs, so an index created after the spec was written is picked up and a
/// dropped one falls out. System indexes are not table data and are never
/// mirrored.
async fn resolve_maintained_indexes(
    dataset: &Dataset,
    details: &MemWalIndexDetails,
) -> Result<(Vec<String>, OnUnsupportedIndex)> {
    if !details.maintain_all_indexes {
        return Ok((
            details.maintained_indexes.clone(),
            OnUnsupportedIndex::Reject,
        ));
    }
    let names = dataset
        .load_indices()
        .await?
        .iter()
        .filter(|index| !lance_index::is_system_index(index))
        .map(|index| index.name.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok((names, OnUnsupportedIndex::Skip))
}

/// The writer's per-index settings, as the values plugins read. Naming one
/// index in both `hnsw_params` and `index_overrides` is an error.
fn writer_overrides(
    config: &ShardWriterConfig,
) -> Result<HashMap<String, Arc<dyn Any + Send + Sync>>> {
    let mut overrides = config.index_overrides.clone();
    for (name, params) in &config.hnsw_params {
        if overrides.contains_key(name) {
            return Err(Error::invalid_input(format!(
                "index '{name}' has both HNSW parameters and other writer settings"
            )));
        }
        overrides.insert(name.clone(), Arc::new(params.clone()));
    }
    Ok(overrides)
}

/// Build the in-memory index specs for `index_names`.
///
/// Shared by [`MemWalWriterBuilder::open`] and
/// [`validate_maintained_indexes`], so a set that validates is one the writer
/// can build.
async fn build_index_specs(
    dataset: &Dataset,
    index_names: &[String],
    overrides: &HashMap<String, Arc<dyn Any + Send + Sync>>,
    registry: &MemIndexRegistry,
    resolution: IndexResolution,
    on_unsupported: OnUnsupportedIndex,
) -> Result<Vec<MemIndexSpec>> {
    // The shard schema is the base schema plus `_tombstone`, as
    // `ShardWriter::open` extends it.
    let base_schema = super::arrow_schema_with_field_ids(dataset.schema());
    let shard_arrow = schema_with_tombstone(&base_schema);
    let shard_schema = LanceSchema::try_from(shard_arrow.as_ref())?;
    let shard_pk_columns: Vec<String> = shard_schema
        .unenforced_primary_key()
        .iter()
        .map(|field| field.name.clone())
        .collect();

    let mut index_specs = Vec::with_capacity(index_names.len());
    let mut listed = std::collections::HashSet::new();
    // Only an explicitly named index can opt into nested BTree maintenance.
    let allow_nested_btree =
        resolution != IndexResolution::Initialize && on_unsupported == OnUnsupportedIndex::Reject;
    let mut has_nested_btree = false;
    for index_name in index_names {
        // A name listed twice is one index.
        if !listed.insert(index_name.as_str()) {
            continue;
        }
        // A maintained index can split into multiple physical segments
        // (e.g. `optimize_indices(append)` deltas), which the singular
        // `load_index_by_name` rejects. Every segment carries the same
        // type and params, so take the first match.
        let index_meta = dataset
            .load_indices_by_name(index_name)
            .await?
            .into_iter()
            .next();

        // A dropped index should not prevent an existing shard from opening.
        let Some(index_meta) = index_meta else {
            if resolution != IndexResolution::Open {
                return Err(Error::invalid_input(format!(
                    "Index '{}' from maintained_indexes not found on dataset",
                    index_name
                )));
            }
            log::warn!(
                "index '{}' is named by maintained_indexes but is not on the dataset; \
                 the fresh tier will not maintain it",
                index_name
            );
            continue;
        };

        let type_url = index_meta
            .index_details
            .as_ref()
            .map(|d| d.type_url.as_str())
            .unwrap_or("");
        let Some(plugin) = registry.plugin_for_details_url(type_url).cloned() else {
            // Nobody named this index: it arrived because the table has it and
            // the set is "everything". A kind no plugin maintains must not make
            // the table unwritable, or introducing one upstream would break
            // every table maintaining all of them.
            if on_unsupported == OnUnsupportedIndex::Skip {
                log::warn!(
                    "index '{}' has a type no registered plugin maintains ({}); \
                     the fresh tier will not maintain it",
                    index_name,
                    type_url
                );
                continue;
            }
            return Err(unsupported_index_type(index_name, type_url, registry));
        };

        let columns = match index_meta
            .keyed_fields()
            .iter()
            .map(|field_id| column_path(dataset.schema(), index_name, *field_id))
            .collect::<Result<Vec<_>>>()
        {
            Ok(columns) => columns,
            Err(error) => {
                skip_or_fail(on_unsupported, index_name, error)?;
                continue;
            }
        };

        // Not skipped under maintain-all: resolving reads the base index, and a
        // read that fails once must not drop the index for the writer's life.
        let ctx = ResolveContext::new(
            index_name,
            dataset,
            &index_meta,
            &shard_schema,
            &columns,
            overrides.get(index_name).map(|o| o.as_ref()),
        );
        let nested =
            if allow_nested_btree && (plugin.as_ref() as &dyn Any).is::<BTreeMemIndexPlugin>() {
                NestedBTree::index_field(&index_meta)
                    .and_then(|id| NestedBTree::resolve(index_name, dataset.schema(), id))
            } else {
                None
            };
        let resolved = if let Some(nested) = nested {
            if has_nested_btree {
                return Err(Error::invalid_input(
                    "MemWAL can explicitly maintain only one nested BTree",
                ));
            }
            let version = dataset.manifest().data_storage_format.lance_file_format();
            if !NestedBTree::supports_file_version(version) {
                return Err(Error::invalid_input(format!(
                    "MemWAL index '{index_name}' requires data file version 2.1 or later for a nested BTree; found {version:?}",
                )));
            }
            has_nested_btree = true;
            ResolvedIndex::with_params(vec![nested.path().to_string()], nested)
                .with_field_ids(index_meta.keyed_fields().to_vec())
        } else {
            plugin.resolve(&ctx).await?
        };
        if ctx.overrides_ignored() {
            warn!(
                index = index_name,
                plugin = plugin.name(),
                "writer settings for this index were ignored: its plugin reads none"
            );
        }

        let field_ids =
            match resolved.field_ids {
                // The index's own columns keep its own field ids.
                None if resolved.columns == columns => Ok(index_meta.keyed_fields().to_vec()),
                None => resolved
                    .columns
                    .iter()
                    .map(|column| {
                        shard_schema.field(column).map(|field| field.id).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "index '{index_name}' resolved to column '{column}', which is not \
                             in the shard schema"
                        ))
                    })
                    })
                    .collect::<Result<Vec<_>>>(),
                Some(field_ids) => Ok(field_ids),
            };
        let field_ids = match field_ids {
            Ok(field_ids) => field_ids,
            Err(error) => {
                skip_or_fail(on_unsupported, index_name, error)?;
                continue;
            }
        };

        let spec = MemIndexSpec {
            name: index_name.clone(),
            field_ids,
            columns: resolved.columns,
            plugin,
            params: resolved.params,
        };

        // Nobody named this one, so a table must not become unwritable for
        // merely having an index the writer cannot build.
        if on_unsupported == OnUnsupportedIndex::Skip
            && let Err(error) = validate_index_specs(
                std::slice::from_ref(&spec),
                shard_arrow.as_ref(),
                &shard_schema,
                &shard_pk_columns,
            )
        {
            skip_or_fail(on_unsupported, index_name, error)?;
            continue;
        }
        index_specs.push(spec);
    }
    Ok(index_specs)
}

/// Under maintain-all, skip an index the writer cannot build so the table stays
/// writable; otherwise refuse it.
fn skip_or_fail(on_unsupported: OnUnsupportedIndex, index_name: &str, error: Error) -> Result<()> {
    if on_unsupported == OnUnsupportedIndex::Reject {
        return Err(error);
    }
    log::warn!(
        "index '{index_name}' is not one the fresh tier can maintain ({error}); it will not be \
         maintained"
    );
    Ok(())
}

/// The path a query uses for field `field_id`: its name at the top level, and
/// its full path from the root when nested.
fn column_path(schema: &LanceSchema, index_name: &str, field_id: FieldId) -> Result<String> {
    let ancestry = schema.field_ancestry_by_id(field_id).ok_or_else(|| {
        Error::invalid_input(format!(
            "index '{index_name}' names field {field_id}, which is not in the dataset schema"
        ))
    })?;
    match ancestry.as_slice() {
        [field] => Ok(field.name.clone()),
        _ => schema.field_path_minimal(field_id),
    }
}

/// Whether the MemWAL can maintain `index_names` on `dataset`.
///
/// Applies the same rules [`ShardWriter::open`] does, so a set that passes here
/// is a set the writer can open. [`InitializeMemWalBuilder::execute`] runs it
/// before committing; it is public so a caller inferring a set can ask the same
/// question first. A type url alone cannot decide this: a plugin also checks
/// the column. HNSW accepts `FixedSizeList<Float16>` and `FixedSizeList<Float32>`.
///
/// All-or-nothing: it reports the first index it cannot maintain rather than
/// returning a usable subset, so a caller inferring a set surfaces the error
/// instead of dropping an index it believes is maintained.
///
/// Judges `dataset` as given; see the module-level limitations.
///
/// A plugin may read the base index while resolving it.
pub async fn validate_maintained_indexes(dataset: &Dataset, index_names: &[String]) -> Result<()> {
    validate_maintained_indexes_with(dataset, index_names, &MemIndexRegistry::default()).await
}

/// [`validate_maintained_indexes`] against `registry`, the plugins the writers
/// will open with.
pub async fn validate_maintained_indexes_with(
    dataset: &Dataset,
    index_names: &[String],
    registry: &MemIndexRegistry,
) -> Result<()> {
    validate_named_indexes(dataset, index_names, registry, IndexResolution::Initialize).await
}

async fn validate_named_indexes(
    dataset: &Dataset,
    index_names: &[String],
    registry: &MemIndexRegistry,
    resolution: IndexResolution,
) -> Result<()> {
    // This standalone check validates the named set without writer overrides.
    let index_specs = build_index_specs(
        dataset,
        index_names,
        &HashMap::new(),
        registry,
        resolution,
        OnUnsupportedIndex::Reject,
    )
    .await?;

    // The shard schema is base + `_tombstone`, as `ShardWriter::open` extends
    // it; field ids and the primary key resolve against that, not the base.
    let base_schema = super::arrow_schema_with_field_ids(dataset.schema());
    let schema = schema_with_tombstone(&base_schema);
    let lance_schema = LanceSchema::try_from(schema.as_ref())?;
    let pk_columns: Vec<String> = lance_schema
        .unenforced_primary_key()
        .iter()
        .map(|field| field.name.clone())
        .collect();

    validate_index_specs(&index_specs, schema.as_ref(), &lance_schema, &pk_columns)
}

#[cfg(test)]
mod tests {
    use super::super::scanner::{LsmScanner, ShardSnapshot, SsTableCache};
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, Int32Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
    };
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
    use lance_index::IndexType;
    use lance_index::scalar::inverted::DocumentGranularity;
    use lance_index::scalar::{InvertedIndexParams, ScalarIndexParams};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_table::feature_flags::{
        FLAG_COVERED_INDEX_METADATA, FLAG_INDEPENDENT_COVERING_FIELDS,
    };
    use lance_table::format::IndexMetadata;
    use rstest::rstest;
    use std::sync::Mutex;
    use std::time::Duration;
    use tracing_subscriber::prelude::*;

    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::session::Session;

    mod clone;

    type StatsFields = HashMap<&'static str, String>;

    #[derive(Clone, Default)]
    struct StatsEvents(Arc<Mutex<Vec<StatsFields>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for StatsEvents {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let fields = event.metadata().fields();
            if fields.field("put_throughput").is_some()
                || fields.field("backpressure_active_count").is_some()
            {
                let mut values = HashMap::new();
                event.record(
                    &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                        values.insert(field.name(), format!("{value:?}"));
                    },
                );
                self.0.lock().unwrap().push(values);
            }
        }
    }

    #[rstest]
    #[case::default(None, Some(Duration::from_secs(60)))]
    #[case::custom(Some(Some(Duration::from_millis(25))), Some(Duration::from_millis(25)))]
    #[case::disabled(Some(None), None)]
    #[case::zero(Some(Some(Duration::ZERO)), None)]
    #[case::far_future(Some(Some(Duration::MAX)), None)]
    #[tokio::test(start_paused = true)]
    async fn periodic_writer_stats(
        #[case] configured: Option<Option<Duration>>,
        #[case] expected: Option<Duration>,
        #[values(true, false)] enable_memtable: bool,
    ) {
        let mut dataset = id_v_dataset("memory://", &[1]).await;
        dataset.initialize_mem_wal().execute().await.unwrap();
        let events = StatsEvents::default();
        let _subscriber =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(events.clone()));
        let shard = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard)
            .with_options(WriterOptions {
                enable_memtable: Some(enable_memtable),
                durable_write: Some(false),
                stats_log_interval: configured,
                ..Default::default()
            })
            .open()
            .await
            .unwrap();
        let writer = Arc::new(writer);
        let shared = writer.clone();
        shared
            .put(vec![id_v_batch(&id_v_schema(), &[2])])
            .await
            .unwrap();
        drop(shared);
        tokio::task::yield_now().await;

        let period = expected.unwrap_or(Duration::from_secs(60));
        tokio::time::advance(period - Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(events.0.lock().unwrap().is_empty(), "premature stats");
        for step in [Duration::from_millis(1), period] {
            tokio::time::advance(step).await;
            tokio::task::yield_now().await;
            let samples = std::mem::take(&mut *events.0.lock().unwrap());
            if expected.is_some() {
                let [summary, pressure] = samples.as_slice() else {
                    panic!("expected one stats sample for shard {shard}, got {samples:?}");
                };
                assert_eq!(summary["prefix"], format!("{:?}", shard.to_string()));
                assert_eq!(summary["put_count"], "1");
                assert!(summary.contains_key("wal_flush_count"));
                assert!(summary.contains_key("memtable_flush_count"));
                assert_eq!(pressure["prefix"], summary["prefix"]);
                assert_eq!(pressure["backpressure_active_count"], "0");
                assert!(pressure.contains_key("active_bytes"));
            } else {
                assert!(samples.is_empty());
            }
        }

        // A stats handle can outlive both explicit close and the final writer owner.
        let stats = writer.stats_handle();
        if configured.is_none() || expected.is_none() {
            Arc::into_inner(writer).unwrap().close().await.unwrap();
        } else {
            drop(writer);
        }
        let before = events.0.lock().unwrap().len();
        tokio::time::advance(period * 2).await;
        tokio::task::yield_now().await;
        assert_eq!(events.0.lock().unwrap().len(), before);
        assert_eq!(stats.snapshot().put_count, 1);
    }

    #[tokio::test]
    async fn unversioned_writer_settings_require_opt_in() {
        let dataset = id_v_dataset("memory://", &[1]).await;
        let shard_id = Uuid::new_v4();
        let defaults = HashMap::from([
            ("durable_write".into(), "false".into()),
            ("max_memtable_rows".into(), "1".into()),
        ]);
        let config = dataset
            .mem_wal_writer_builder(shard_id)
            .resolve_config(&defaults)
            .unwrap();
        assert!(config.durable_write);
        assert_eq!(
            config.max_memtable_rows,
            ShardWriterConfig::default().max_memtable_rows
        );
        let config = dataset
            .mem_wal_writer_builder(shard_id)
            .with_unversioned_defaults()
            .resolve_config(&defaults)
            .unwrap();
        assert!(!config.durable_write);
        assert_eq!(config.max_memtable_rows, 1);
    }

    #[rstest]
    #[case::fractional_millisecond(Duration::from_micros(1500))]
    #[case::overflow(Duration::MAX)]
    #[tokio::test]
    async fn writer_defaults_reject_lossy_intervals_before_commit(#[case] interval: Duration) {
        let mut dataset = id_v_dataset("memory://", &[1]).await;
        let version = dataset.manifest.version;
        let err = dataset
            .initialize_mem_wal()
            .writer_defaults(WriterOptions {
                max_wal_flush_interval: Some(Some(interval)),
                ..Default::default()
            })
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("max_wal_flush_interval_ms"));
        assert!(err.to_string().contains(&format!("{interval:?}")));
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    #[rstest]
    #[case::no_ticker("max_wal_flush_interval_ms", "none", "max_wal_flush_interval")]
    #[case::zero_interval("max_wal_flush_interval_ms", "0", "max_wal_flush_interval")]
    #[case::long_interval("max_wal_flush_interval_ms", "60001", "max_wal_flush_interval")]
    #[case::zero_scan_batch("manifest_scan_batch_size", "0", "manifest_scan_batch_size")]
    #[case::zero_batches("max_memtable_batches", "0", "max_memtable_batches")]
    #[case::zero_rows("max_memtable_rows", "0", "max_memtable_rows")]
    #[case::zero_size("max_memtable_size", "0", "max_memtable_size")]
    #[case::invalid_hnsw("hnsw.vec.idx.num_edges", "0", "vec.idx")]
    #[case::short_blob_deadline("blob_upload_deadline_ms", "200", "blob_upload_deadline")]
    #[case::no_puts_in_flight("max_in_flight_wal_puts", "0", "max_in_flight_wal_puts")]
    #[case::too_many_puts_in_flight("max_in_flight_wal_puts", "5", "max_in_flight_wal_puts")]
    #[tokio::test]
    async fn invalid_writer_defaults_fail_before_commit(
        #[case] key: &str,
        #[case] value: &str,
        #[case] expected: &str,
    ) {
        let mut dataset = id_v_dataset("memory://", &[1]).await;
        let version = dataset.manifest.version;
        let err = dataset
            .initialize_mem_wal()
            .add_writer_config_default(key, value)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains(expected), "{err}");
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    /// Cleanup reads these from the table, so a writer opened with its own
    /// config still uses the table's. Sophon opens writers this way.
    #[allow(deprecated)]
    #[tokio::test]
    async fn writer_takes_blob_settings_from_the_table() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .blob_upload_deadline(Duration::from_secs(60))
            .max_in_flight_wal_puts(2)
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        let mut config = ShardWriterConfig::new(shard_id);
        config.blob_upload_deadline = Duration::from_secs(600);
        let writer = dataset.mem_wal_writer(shard_id, config).await.unwrap();
        assert_eq!(
            writer.config().blob_upload_deadline,
            Duration::from_secs(60)
        );
        assert_eq!(writer.config().max_in_flight_wal_puts, 2);
        writer.close().await.unwrap();
    }

    #[tokio::test]
    async fn wal_only_defaults_require_a_positive_queue_budget() {
        let mut dataset = id_v_dataset("memory://", &[1]).await;
        let err = dataset
            .initialize_mem_wal()
            .writer_defaults(WriterOptions {
                enable_memtable: Some(false),
                max_unflushed_memtable_bytes: Some(0),
                ..Default::default()
            })
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("max_unflushed_memtable_bytes"),
            "{err}"
        );
    }

    #[rstest]
    #[case::all(None)]
    #[case::named(Some(["vector_idx"]))]
    #[tokio::test]
    async fn writer_defaults_must_leave_room_for_maintained_indexes(
        #[case] names: Option<[&str; 1]>,
    ) {
        let mut dataset = dataset_with_vector_index("memory://", DataType::Float32).await;
        let version = dataset.manifest.version;
        let defaults = WriterOptions {
            max_memtable_size: Some(1024 * 1024),
            max_unflushed_memtable_bytes: Some(2 * 1024 * 1024),
            ..Default::default()
        };
        let mut init = dataset
            .initialize_mem_wal()
            .writer_defaults(defaults.clone());
        if let Some(names) = names {
            init = init.maintained_indexes(names);
        }
        let err = init.execute().await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("max_unflushed_memtable_bytes"),
            "{err}"
        );
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);

        // Retry the named selection without the index that exceeded the budget.
        if names.is_some() {
            dataset
                .initialize_mem_wal()
                .maintained_indexes(Vec::<String>::new())
                .writer_defaults(defaults)
                .execute()
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn writer_defaults_preserve_optional_intervals_and_index_overrides() {
        let mut dataset = id_v_dataset("memory://", &[1]).await;
        dataset
            .initialize_mem_wal()
            .writer_defaults(WriterOptions {
                max_wal_flush_interval: Some(Some(Duration::from_micros(500))),
                ..Default::default()
            })
            .add_writer_config_default("hnsw.a.b.num_edges", "8")
            .add_writer_config_default("hnsw.other.num_edges", "12")
            .writer_defaults(WriterOptions {
                max_wal_flush_interval: Some(Some(Duration::from_micros(1000))),
                stats_log_interval: Some(None),
                hnsw_params: HashMap::from([(
                    "c".into(),
                    HnswBuildParams {
                        prefetch_distance: Some(9),
                        ..HnswBuildParams::default().num_edges(12)
                    },
                )]),
                ..Default::default()
            })
            .execute()
            .await
            .unwrap();
        let defaults = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .writer_config_defaults;
        let inherited = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .resolve_config(&defaults)
            .unwrap();
        assert_eq!(
            inherited.max_wal_flush_interval,
            Some(Duration::from_millis(1))
        );

        let builder = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_max_wal_flush_interval(Duration::from_micros(500));
        let config = builder
            .with_options(WriterOptions {
                hnsw_params: HashMap::from([("other".into(), HnswBuildParams::default())]),
                ..Default::default()
            })
            .resolve_config(&defaults)
            .unwrap();
        assert_eq!(
            config.max_wal_flush_interval,
            Some(Duration::from_micros(500))
        );
        assert_eq!(config.hnsw_params["c"].prefetch_distance, Some(9));
        assert_eq!(config.stats_log_interval, None);
        assert_eq!(
            config.hnsw_params["a.b"].ef_construction,
            super::super::index::mem_wal_hnsw_default().ef_construction
        );
        assert_eq!(config.hnsw_params["a.b"].m, 8);
        assert_eq!(config.hnsw_params["other"], HnswBuildParams::default());
    }

    fn id_v_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("v", DataType::Int32, true),
        ]))
    }

    /// A dataset of 256 rows with an IVF vector index `vector_idx` over a
    /// `FixedSizeList<item_type>` column.
    async fn dataset_with_vector_index(uri: &str, item_type: DataType) -> Dataset {
        use crate::index::vector::VectorIndexParams;
        use arrow_array::ArrayRef;
        use arrow_array::builder::{
            FixedSizeListBuilder, Float16Builder, Float32Builder, Float64Builder,
        };
        use lance_linalg::distance::DistanceType;

        const ROWS: i32 = 256;
        const DIM: i32 = 4;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", item_type.clone(), true)), DIM),
                true,
            ),
        ]));

        let vectors: ArrayRef = match item_type {
            DataType::Float16 => {
                let mut builder = FixedSizeListBuilder::new(Float16Builder::new(), DIM);
                for row in 0..ROWS {
                    for d in 0..DIM {
                        builder
                            .values()
                            .append_value(half::f16::from_f32((row * DIM + d) as f32));
                    }
                    builder.append(true);
                }
                Arc::new(builder.finish())
            }
            DataType::Float32 => {
                let mut builder = FixedSizeListBuilder::new(Float32Builder::new(), DIM);
                for row in 0..ROWS {
                    for d in 0..DIM {
                        builder.values().append_value((row * DIM + d) as f32);
                    }
                    builder.append(true);
                }
                Arc::new(builder.finish())
            }
            DataType::Float64 => {
                let mut builder = FixedSizeListBuilder::new(Float64Builder::new(), DIM);
                for row in 0..ROWS {
                    for d in 0..DIM {
                        builder.values().append_value((row * DIM + d) as f64);
                    }
                    builder.append(true);
                }
                Arc::new(builder.finish())
            }
            other => panic!("unhandled vector item type {other:?}"),
        };

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from((0..ROWS).collect::<Vec<_>>())),
                vectors,
            ],
        )
        .unwrap();

        let reader = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_string()),
                &VectorIndexParams::ivf_flat(1, DistanceType::L2),
                true,
            )
            .await
            .unwrap();
        dataset
    }

    fn id_v_batch(schema: &Arc<ArrowSchema>, ids: &[i32]) -> RecordBatch {
        let vs: Vec<i32> = ids.iter().map(|i| i * 10).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.to_vec())),
                Arc::new(Int32Array::from(vs)),
            ],
        )
        .unwrap()
    }

    /// A dataset with the `id`/`v` schema holding `ids`, ready for MemWAL.
    async fn id_v_dataset(uri: &str, ids: &[i32]) -> Dataset {
        let schema = id_v_schema();
        let batches: Vec<_> = if ids.is_empty() {
            Vec::new()
        } else {
            vec![Ok(id_v_batch(&schema, ids))]
        };
        let reader = RecordBatchIterator::new(batches, schema);
        Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap()
    }

    fn sharding_spec(spec_id: u32) -> ShardingSpec {
        ShardingSpec {
            spec_id,
            fields: Vec::new(),
        }
    }

    #[rstest]
    #[case::manual_accepts_manual(Vec::new(), MANUAL_SHARD_SPEC_ID, MANUAL_SHARD_SPEC_ID)]
    #[case::automatic_resolves_default(vec![sharding_spec(1)], MANUAL_SHARD_SPEC_ID, 1)]
    #[case::automatic_accepts_explicit_match(vec![sharding_spec(1)], 1, 1)]
    fn test_writer_shard_spec_resolution_accepts_valid_identity(
        #[case] sharding_specs: Vec<ShardingSpec>,
        #[case] configured_spec_id: u32,
        #[case] expected_spec_id: u32,
    ) {
        let details = MemWalIndexDetails {
            sharding_specs,
            ..Default::default()
        };

        let resolved = resolve_writer_shard_spec_id(&details, configured_spec_id).unwrap();
        assert_eq!(resolved, expected_spec_id);
    }

    #[rstest]
    #[case::manual_rejects_automatic(Vec::new(), 1, "manual sharding", false)]
    #[case::automatic_rejects_other(vec![sharding_spec(1)], 2, "sharding spec id 1", false)]
    #[case::multiple_specs_are_unsupported(
        vec![sharding_spec(1), sharding_spec(2)],
        0,
        "found 2",
        true
    )]
    fn test_writer_shard_spec_resolution_rejects_invalid_identity(
        #[case] sharding_specs: Vec<ShardingSpec>,
        #[case] configured_spec_id: u32,
        #[case] expected_message: &str,
        #[case] is_not_supported: bool,
    ) {
        let details = MemWalIndexDetails {
            sharding_specs,
            ..Default::default()
        };

        let error = resolve_writer_shard_spec_id(&details, configured_spec_id).unwrap_err();
        if is_not_supported {
            assert!(matches!(&error, Error::NotSupported { .. }));
        } else {
            assert!(matches!(&error, Error::InvalidInput { .. }));
        }
        assert!(error.to_string().contains(expected_message), "{error}");
    }

    #[tokio::test]
    async fn test_validate_maintained_indexes_rejects_f64_vector_column() {
        // A `FixedSizeList<Float64>` vector index is a valid durable index whose
        // type url resolves to `Hnsw` like any other, but the memtable HNSW only
        // accepts Float16 and Float32.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let dataset = dataset_with_vector_index(&uri, DataType::Float64).await;

        let index_meta = dataset
            .load_indices_by_name("vector_idx")
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(
            MemIndexRegistry::default()
                .plugin_for_details_url(
                    index_meta.index_details.as_ref().unwrap().type_url.as_str()
                )
                .map(|plugin| plugin.name()),
            Some("Hnsw"),
            "the type url cannot see the column type"
        );

        let error = validate_maintained_indexes(&dataset, &["vector_idx".to_string()])
            .await
            .expect_err("a Float64 vector column is not maintainable");
        assert!(
            error.to_string().contains("FixedSizeList<Float32>"),
            "unexpected error: {error}"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_maintain_float_vector_index(
        #[values(DataType::Float16, DataType::Float32)] element_type: DataType,
        #[values(false, true)] maintain_all: bool,
    ) {
        let mut dataset = dataset_with_vector_index("memory://", element_type).await;
        validate_maintained_indexes(&dataset, &["vector_idx".to_string()])
            .await
            .unwrap();
        let mut builder = dataset.initialize_mem_wal().unsharded();
        if !maintain_all {
            builder = builder.maintained_indexes(["vector_idx"]);
        }
        builder.execute().await.unwrap();
        let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
        let config = ShardWriterConfig::new_with_registry(Uuid::nil(), MemIndexRegistry::default());
        let specs =
            maintained_index_specs(&dataset, &details, &config, IndexResolution::Initialize)
                .await
                .unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "vector_idx");
        assert_eq!(specs[0].plugin.name(), "Hnsw");
    }

    /// An index that covers nothing is maintainable: its recorded details
    /// state the distance type, so there is no file to open.
    ///
    /// A table can register WAL before it holds enough vectors to train, and
    /// validation refusing the definition would leave the index outside the
    /// maintained set for the life of the table — the set is a snapshot, so
    /// training it later does not add it back.
    #[tokio::test]
    async fn test_validate_maintained_indexes_accepts_a_definition() {
        use crate::index::vector::VectorIndexParams;
        use lance_linalg::distance::DistanceType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            true,
        )]));
        let reader = RecordBatchIterator::new(vec![], schema.clone());
        let mut dataset = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".to_string()),
                &VectorIndexParams::ivf_pq(4, 8, 2, DistanceType::Cosine, 1),
                true,
            )
            .await
            .unwrap();
        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert!(
            indices[0]
                .fragment_bitmap
                .as_ref()
                .is_some_and(roaring::RoaringBitmap::is_empty),
            "an empty table trains nothing, so the index covers no rows"
        );

        validate_maintained_indexes(&dataset, &["vector_idx".to_string()])
            .await
            .expect("a definition is maintainable");
    }

    #[tokio::test]
    async fn test_validate_maintained_indexes_accepts_btree() {
        // Guards the shard-schema plumbing: validation resolves field ids against
        // base + `_tombstone`, so a scalar index on an ordinary column must pass.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1, 2, 3]).await;
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        validate_maintained_indexes(&dataset, &["id_idx".to_string()])
            .await
            .expect("a BTree index on an Int32 column is maintainable");
    }

    #[tokio::test]
    async fn test_validate_maintained_indexes_rejects_unmaintainable_kind() {
        // A zone map is a valid durable index the memtable cannot build. The
        // error names it, so a caller validating a set knows which to drop.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1, 2, 3]).await;
        dataset
            .create_index(
                &["v"],
                IndexType::ZoneMap,
                Some("v_zonemap".to_string()),
                &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap),
                true,
            )
            .await
            .unwrap();

        let error = validate_maintained_indexes(&dataset, &["v_zonemap".to_string()])
            .await
            .expect_err("the memtable cannot build a zone map index");
        assert!(
            error.to_string().contains("v_zonemap"),
            "the error must name the index: {error}"
        );
    }

    #[tokio::test]
    async fn test_validate_maintained_indexes_rejects_unknown_name() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let dataset = id_v_dataset(&uri, &[1]).await;

        let error = validate_maintained_indexes(&dataset, &["nope".to_string()])
            .await
            .expect_err("an index that does not exist cannot be maintained");
        assert!(
            error.to_string().contains("not found"),
            "unexpected: {error}"
        );
    }

    /// Remove the MemWAL index the way a disable does.
    async fn remove_mem_wal_index(dataset: &mut Dataset) {
        let mem_wal = dataset
            .load_index_by_name(MEM_WAL_INDEX_NAME)
            .await
            .unwrap()
            .expect("MemWAL index present");
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![],
                removed_indices: vec![mem_wal],
            },
            None,
        );
        *dataset = CommitBuilder::new(Arc::new(dataset.clone()))
            .execute(transaction)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_initialize_mem_wal_mints_a_fresh_dir_id_each_time() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;

        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let first = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        assert_eq!(first.len(), 8, "dir_id is 8 hex characters: {first}");
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()), "{first}");

        remove_mem_wal_index(&mut dataset).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let second = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        assert_ne!(
            first, second,
            "a re-initialized MemWAL reused its predecessor's directory"
        );
    }

    #[tokio::test]
    async fn test_shard_listing_ignores_unreferenced_mem_wal_directories() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;

        let store = dataset.storage(None).await.unwrap();
        let base_path = dataset.branch_location().path;
        let ours = Uuid::new_v4();
        for (dir, shard) in [
            (dir_id.as_str(), ours),
            ("ffffffff", Uuid::new_v4()),
            ("", Uuid::new_v4()),
        ] {
            let path = super::super::util::shard_manifest_path(&base_path, dir, &shard)
                .join("version_hint.json");
            store
                .put_payload(&path, b"{}".to_vec().into())
                .await
                .unwrap();
        }

        assert_eq!(
            dataset.list_mem_wal_latest_shard_ids().await.unwrap(),
            vec![ours],
            "only the referenced MemWAL directory is listed"
        );
    }

    #[tokio::test]
    async fn test_initialize_mem_wal_rejects_unmaintainable_index() {
        // Initialization persists the set, so it must apply the writer's rules
        // itself: a Float64 vector index committed here leaves the table unwritable.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = dataset_with_vector_index(&uri, DataType::Float64).await;

        let error = dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["vector_idx"])
            .execute()
            .await
            .expect_err("a Float64 vector column is not maintainable");
        assert!(
            error.to_string().contains("FixedSizeList<Float32>"),
            "unexpected error: {error}"
        );
        assert!(
            dataset.mem_wal_index_details().await.unwrap().is_none(),
            "a rejected maintained set must not be committed"
        );
    }

    #[tokio::test]
    async fn test_initialize_mem_wal_rejects_unhashable_primary_key() {
        // A Float64 key can be installed through field metadata, but LSM
        // reads cannot hash it; initialization must refuse it up front.
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Float64,
            false,
        )]));
        let reader = RecordBatchIterator::new(Vec::new(), schema);
        let mut dataset = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .update_field_metadata()
            .update(
                "id",
                [(
                    lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
                    "1",
                )],
            )
            .unwrap()
            .await
            .unwrap();

        let error = dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .expect_err("a Float64 primary key cannot be hashed");
        assert!(
            error.to_string().contains("unsupported type Float64"),
            "unexpected error: {error}"
        );
        assert!(
            dataset.mem_wal_index_details().await.unwrap().is_none(),
            "a rejected MemWAL must not be committed"
        );
    }

    /// "Maintain everything" is an intent, not a list: an index built after the
    /// spec is maintained without anyone updating it, and a dropped one falls
    /// out. The set is resolved from the table each time it is asked for.
    #[tokio::test]
    async fn test_maintain_all_picks_up_an_index_built_later() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[]).await;

        // Installed with no indexes on the table at all.
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let details = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .expect("initialized");
        assert!(
            details.maintain_all_indexes,
            "an unnamed set is the intent to maintain everything"
        );
        assert!(
            details.maintained_indexes.is_empty(),
            "the intent is persisted, not a snapshot of the table's indexes"
        );
        let (resolved, _) = resolve_maintained_indexes(&dataset, &details)
            .await
            .unwrap();
        assert!(resolved.is_empty(), "the table has no indexes yet");

        // An index built afterwards is maintained with no further call.
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let (resolved, on_unsupported) = resolve_maintained_indexes(&dataset, &details)
            .await
            .unwrap();
        assert_eq!(
            resolved,
            vec!["id_idx".to_string()],
            "an index built after the spec is maintained without updating it"
        );
        assert_eq!(
            on_unsupported,
            OnUnsupportedIndex::Skip,
            "nobody named these, so a kind the writer cannot mirror is skipped"
        );

        // A named set is the opposite on both counts.
        dataset
            .update_mem_wal_maintained_indexes(Some(Vec::new()))
            .await
            .unwrap();
        let named = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .expect("initialized");
        assert!(!named.maintain_all_indexes);
        let (resolved, on_unsupported) =
            resolve_maintained_indexes(&dataset, &named).await.unwrap();
        assert!(
            resolved.is_empty(),
            "an empty named set maintains nothing, even though the table has an index"
        );
        assert_eq!(on_unsupported, OnUnsupportedIndex::Reject);
    }

    /// The maintained set moves in both directions, and nothing else in the
    /// index moves with it.
    ///
    /// The sharding spec, the shard count, what has been compacted and the
    /// writer defaults all live in the same message, so a careless update would
    /// take them with it. An unchanged set must not commit at all, and a
    /// rejected one must leave the committed set alone.
    #[tokio::test]
    async fn test_update_mem_wal_maintained_indexes_moves_only_that_set() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1, 2]).await;
        for (columns, name) in [(&["id"][..], "id_idx"), (&["v"][..], "v_idx")] {
            dataset
                .create_index(
                    columns,
                    IndexType::BTree,
                    Some(name.to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
        }
        dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["id_idx", "v_idx"])
            .execute()
            .await
            .unwrap();
        let before = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .expect("initialized");

        // Narrowing.
        dataset
            .update_mem_wal_maintained_indexes(Some(vec!["id_idx".to_string()]))
            .await
            .expect("dropping one from the set is allowed");
        let after = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .expect("still initialized");
        assert_eq!(after.maintained_indexes, vec!["id_idx".to_string()]);
        assert_eq!(after.sharding_specs, before.sharding_specs);
        assert_eq!(after.num_shards, before.num_shards);
        assert_eq!(after.compacted_sstables, before.compacted_sstables);
        assert_eq!(after.writer_config_defaults, before.writer_config_defaults);

        // Unchanged: no commit at all.
        let version = dataset.manifest.version;
        dataset
            .update_mem_wal_maintained_indexes(Some(vec!["id_idx".to_string()]))
            .await
            .unwrap();
        assert_eq!(
            dataset.manifest.version, version,
            "an unchanged set must not commit"
        );

        // Refused, and the committed set is left alone.
        let error = dataset
            .update_mem_wal_maintained_indexes(Some(vec!["nope".to_string()]))
            .await
            .expect_err("an unknown index must be refused");
        assert!(error.to_string().contains("nope"), "unexpected: {error}");
        assert_eq!(
            dataset
                .mem_wal_index_details()
                .await
                .unwrap()
                .expect("still initialized")
                .maintained_indexes,
            vec!["id_idx".to_string()],
        );

        // Growing again, then emptying: both are sets, not an uninstall.
        dataset
            .update_mem_wal_maintained_indexes(Some(vec![
                "id_idx".to_string(),
                "v_idx".to_string(),
            ]))
            .await
            .expect("adding one back is allowed");
        dataset
            .update_mem_wal_maintained_indexes(Some(Vec::new()))
            .await
            .expect("an empty set is allowed");
        assert!(
            dataset
                .mem_wal_index_details()
                .await
                .unwrap()
                .expect("still initialized after emptying the set")
                .maintained_indexes
                .is_empty()
        );
    }

    #[tokio::test]
    async fn test_update_mem_wal_maintained_indexes_requires_an_initialized_mem_wal() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;

        let error = dataset
            .update_mem_wal_maintained_indexes(Some(vec!["id_idx".to_string()]))
            .await
            .expect_err("no MemWAL to update");
        assert!(
            error.to_string().contains("not initialized"),
            "unexpected: {error}"
        );
        assert!(dataset.mem_wal_index_details().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_initialize_mem_wal_rejects_unknown_index_name() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;

        let error = dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["nope"])
            .execute()
            .await
            .expect_err("maintained_indexes must reference existing indexes");
        assert!(
            error.to_string().contains("nope") && error.to_string().contains("not found"),
            "unexpected error: {error}"
        );
        assert!(dataset.mem_wal_index_details().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_prewarm_mem_wal_opens_and_warms_indexes() {
        // `prewarm_mem_wal` opens each SSTable (into the base
        // dataset's session + the supplied cache) and warms its indexes. We
        // place an SSTable dataset with a BTree index at the
        // canonical `{base}/_mem_wal/{shard}/{folder}` path, prewarm it via a
        // snapshot, and assert the generation is cached and its index loadable.
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let schema = id_v_schema();

        // Base dataset (1-row sentinel).
        let reader = RecordBatchIterator::new([Ok(id_v_batch(&schema, &[-1]))], schema.clone());
        let base = Dataset::write(reader, &base_uri, Some(WriteParams::default()))
            .await
            .unwrap();

        // SSTable with a BTree index on `id`.
        let shard_id = Uuid::new_v4();
        let folder = "deadbeef_gen_1";
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, folder);
        let reader =
            RecordBatchIterator::new([Ok(id_v_batch(&schema, &[1, 2, 3]))], schema.clone());
        let mut gen_ds = Dataset::write(reader, &gen_uri, Some(WriteParams::default()))
            .await
            .unwrap();
        gen_ds
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        let snapshot = ShardSnapshot::new(shard_id)
            .with_current_generation(2)
            .with_sstable(1, folder.to_string());

        let cache: Arc<dyn DatasetCache> = Arc::new(SsTableCache::new(4));
        base.prewarm_mem_wal(std::slice::from_ref(&snapshot), Some(&cache))
            .await
            .expect("prewarm must open the generation and warm its index");
        let diagnostics = base.session().cache_diagnostics();
        let warm_activity = &diagnostics.index.activity.warm;
        assert!(warm_activity.attempts > 0);
        assert!(warm_activity.loads_succeeded > 0);

        // The generation is resident in the cache (same session), with its
        // index loadable — a later lookup that opens this path is a pure hit.
        let warmed = cache
            .get_or_open(&gen_uri, Some(base.session()), base.store_params().cloned())
            .await
            .unwrap();
        assert_eq!(warmed.load_indices().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_prewarm_mem_wal_empty_is_noop() {
        // No snapshots / no SSTables: prewarm is a clean no-op.
        let tmp = tempfile::tempdir().unwrap();
        let base_uri = format!("{}/base", tmp.path().to_str().unwrap());
        let schema = id_v_schema();
        let reader = RecordBatchIterator::new([Ok(id_v_batch(&schema, &[-1]))], schema.clone());
        let base = Dataset::write(reader, &base_uri, Some(WriteParams::default()))
            .await
            .unwrap();

        base.prewarm_mem_wal(&[], None).await.unwrap();

        let empty = ShardSnapshot::new(Uuid::new_v4()).with_current_generation(1);
        base.prewarm_mem_wal(std::slice::from_ref(&empty), None)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_mem_wal_writer_uses_automatic_sharding_spec() {
        let uri = "memory://";
        let schema = id_v_schema();
        let reader = RecordBatchIterator::new([Ok(id_v_batch(&schema, &[1]))], schema.clone());
        let mut dataset = Dataset::write(reader, uri, Some(WriteParams::default()))
            .await
            .unwrap();
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        let manifest = writer.manifest().await.unwrap().unwrap();

        assert_eq!(manifest.shard_spec_id, SHARDING_SPEC_ID);
        writer.close().await.unwrap();
    }

    /// An index the MemTable cannot mirror does not make the table unwritable.
    ///
    /// Nobody named it -- it arrived because the table has it and the set is
    /// "everything" -- so a vector index over `Float64`, which resolves to HNSW
    /// and is then refused on its element type, is skipped rather than failing
    /// every writer open.
    #[tokio::test]
    async fn test_maintain_all_skips_an_index_it_cannot_build() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = dataset_with_vector_index(&uri, DataType::Float64).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .expect("automatic intent must skip an index the MemTable cannot mirror");
    }

    /// An index created after a writer opened still reaches that writer.
    ///
    /// This is the whole point of persisting the intent rather than a resolved
    /// list: nobody has to name the index, and nobody has to reopen the writer.
    #[tokio::test]
    async fn test_refresh_installs_an_index_created_after_the_writer_opened() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = id_v_dataset(&uri, &[1]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        assert!(
            dataset
                .refresh_mem_wal_index_configs(&writer)
                .await
                .unwrap()
                .is_none(),
            "the table has no indexes, so there is nothing to install"
        );

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .refresh_mem_wal_index_configs(&writer)
            .await
            .unwrap()
            .expect("the new index changes the set");

        writer
            .put(vec![id_v_batch(&id_v_schema(), &[2])])
            .await
            .unwrap();
        let refs = writer.in_memory_memtable_refs().await.unwrap();
        assert!(
            refs.active.index_store.get_btree("id_idx").is_some(),
            "the memtable opened after the refresh carries the new index"
        );

        assert!(
            dataset
                .refresh_mem_wal_index_configs(&writer)
                .await
                .unwrap()
                .is_none(),
            "a second pass over an unchanged table freezes nothing"
        );
        writer.close().await.unwrap();
    }

    /// A base vector index rewritten without changing what the memtable builds
    /// from is the same maintained index, so the writer keeps its memtable;
    /// one rebuilt with another distance type is not.
    #[tokio::test]
    async fn refresh_freezes_only_when_a_maintained_index_changes_its_settings() {
        use crate::dataset::optimize::remapping::remap_column_index;
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        use crate::index::vector::VectorIndexParams;
        use lance_linalg::distance::DistanceType;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().to_str().unwrap());
        let mut dataset = dataset_with_vector_index(&uri, DataType::Float32).await;
        // A second fragment under the index, so compaction merges two and the
        // index has to be remapped.
        let rows = dataset.scan().try_into_batch().await.unwrap();
        let ids = Int32Array::from_iter_values(1000..1000 + rows.num_rows() as i32);
        let rows = RecordBatch::try_new(rows.schema(), vec![Arc::new(ids), rows.column(1).clone()])
            .unwrap();
        let schema = rows.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(rows)], schema), None)
            .await
            .unwrap();
        let rebuild = async |dataset: &mut Dataset, params: VectorIndexParams| {
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some("vector_idx".to_string()),
                    &params,
                    true,
                )
                .await
                .unwrap();
        };
        let flat = |distance_type| VectorIndexParams::ivf_flat(1, distance_type);
        rebuild(&mut dataset, flat(DistanceType::L2)).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        let details = async |dataset: &Dataset| {
            dataset.load_indices_by_name("vector_idx").await.unwrap()[0]
                .index_details
                .clone()
        };

        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        remap_column_index(&mut dataset, &["vector"], Some("vector_idx".to_string()))
            .await
            .unwrap();
        assert!(
            dataset
                .refresh_mem_wal_index_configs(&writer)
                .await
                .unwrap()
                .is_none(),
            "a remap keeps the index's settings"
        );

        rebuild(&mut dataset, flat(DistanceType::L2)).await;
        assert!(
            dataset
                .refresh_mem_wal_index_configs(&writer)
                .await
                .unwrap()
                .is_none(),
            "a rebuild with the same settings is the same index"
        );

        // The memtable index uses only the metric; compression belongs to the
        // base index.
        let flat_details = details(&dataset).await;
        rebuild(
            &mut dataset,
            VectorIndexParams::ivf_pq(1, 8, 2, DistanceType::L2, 2),
        )
        .await;
        assert_ne!(details(&dataset).await, flat_details);
        assert!(
            dataset
                .refresh_mem_wal_index_configs(&writer)
                .await
                .unwrap()
                .is_none(),
            "a rebuild that changes only the base index's compression is the same index"
        );

        rebuild(&mut dataset, flat(DistanceType::Cosine)).await;
        dataset
            .refresh_mem_wal_index_configs(&writer)
            .await
            .unwrap()
            .expect("another distance type is another index");
        writer.close().await.unwrap();
    }

    /// A full-text index on a field inside a list of structs is maintained.
    #[tokio::test]
    async fn test_a_full_text_index_inside_a_list_can_be_maintained() {
        let children = arrow_schema::Fields::from(vec![Field::new("name", DataType::Utf8, true)]);
        let values = StructArray::new(
            children.clone(),
            vec![Arc::new(StringArray::from(vec!["alpha"]))],
            None,
        );
        let item = Arc::new(Field::new("item", DataType::Struct(children), true));
        let tags = ListArray::new(
            item,
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1])),
            Arc::new(values),
            None,
        );
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "tags",
            tags.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(tags)]).unwrap();
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, "memory://nested_fts", None)
            .await
            .unwrap();
        let params =
            InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement);
        dataset
            .create_index(
                &["tags.name"],
                IndexType::Inverted,
                Some("tags_fts".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        validate_maintained_indexes(&dataset, &["tags_fts".to_string()])
            .await
            .unwrap();
    }

    /// Maintaining every index skips one on a nested field, so the table stays
    /// writable, and a same-named top-level field's index keeps its own field
    /// id.
    #[rstest]
    #[case::nested_only(false)]
    #[case::beside_a_top_level_namesake(true)]
    #[tokio::test]
    async fn test_maintain_all_skips_a_nested_index(#[case] with_top_level_code: bool) {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let attrs_fields = Fields::from(vec![Field::new("code", DataType::Int32, true)]);
        let mut fields = vec![
            Field::new("id", DataType::Int32, false),
            Field::new("attrs", DataType::Struct(attrs_fields.clone()), true),
        ];
        if with_top_level_code {
            fields.push(Field::new("code", DataType::Int32, true));
        }
        let schema = Arc::new(ArrowSchema::new(fields));
        let rows = |ids: std::ops::Range<i32>| {
            let attrs = StructArray::new(
                attrs_fields.clone(),
                vec![Arc::new(Int32Array::from_iter_values(
                    ids.clone().map(|i| i % 7),
                ))],
                Some(ids.clone().map(|i| i % 3 != 0).collect()),
            );
            let mut columns: Vec<arrow_array::ArrayRef> = vec![
                Arc::new(Int32Array::from_iter_values(ids.clone())),
                Arc::new(attrs),
            ];
            if with_top_level_code {
                columns.push(Arc::new(Int32Array::from_iter_values(ids.map(|i| i % 5))));
            }
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(rows(0..30))], schema.clone()),
            &uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        let mut indexes = vec![("attrs.code", "nested_code_btree")];
        if with_top_level_code {
            indexes.push(("code", "code_btree"));
        }
        for (column, name) in &indexes {
            dataset
                .create_index(
                    &[*column],
                    IndexType::BTree,
                    Some(name.to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
        }
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let expected: Vec<String> = if with_top_level_code {
            vec!["code_btree".to_string()]
        } else {
            Vec::new()
        };
        let shard_id = Uuid::new_v4();
        // Closing flushes the memtable, so the second round reopens over it.
        for round in 0..2 {
            let writer = dataset
                .mem_wal_writer_builder(shard_id)
                .open()
                .await
                .unwrap();
            assert_eq!(
                writer.maintained_index_names().await,
                expected,
                "round {round}"
            );
            writer
                .put(vec![rows(100 * (round + 1)..100 * (round + 1) + 20)])
                .await
                .unwrap();
            writer.close().await.unwrap();
        }
        if with_top_level_code {
            let specs = maintained_index_specs(
                &dataset,
                &require_mem_wal_details(&dataset).await.unwrap(),
                &ShardWriterConfig::new(shard_id),
                IndexResolution::Open,
            )
            .await
            .unwrap();
            assert_eq!(specs.len(), 1);
            assert_eq!(specs[0].columns, vec!["code".to_string()]);
            assert_eq!(
                specs[0].field_ids,
                vec![dataset.schema().field("code").unwrap().id],
                "bound to the top-level field, not the nested one of the same name"
            );
        }
    }

    use super::super::index::BTreeMemIndexPlugin;

    /// Claims a kind no built-in plugin maintains (the base table's zone map)
    /// and maintains and flushes it as a B-tree, on the named column if any.
    #[derive(Debug)]
    struct UnclaimedKindAsBTree(Option<&'static str>);

    #[lance_derive::async_trait]
    impl super::super::index::MemIndexPlugin for UnclaimedKindAsBTree {
        fn name(&self) -> &str {
            "UnclaimedKindAsBTree"
        }
        fn details_message(&self) -> &str {
            "ZoneMapIndexDetails"
        }
        fn flush_index_type(&self) -> IndexType {
            IndexType::BTree
        }
        fn training_criteria(&self) -> lance_index::scalar::registry::TrainingCriteria {
            BTreeMemIndexPlugin.training_criteria()
        }
        async fn resolve(
            &self,
            ctx: &super::super::index::ResolveContext<'_>,
        ) -> Result<super::super::index::ResolvedIndex> {
            let columns = match self.0 {
                Some(column) => vec![column.to_string()],
                None => ctx.columns.to_vec(),
            };
            Ok(super::super::index::ResolvedIndex::plain(columns))
        }
        fn validate(&self, ctx: &super::super::index::MemIndexBuildContext<'_>) -> Result<()> {
            BTreeMemIndexPlugin.validate(ctx)
        }
        fn create(
            &self,
            ctx: &super::super::index::MemIndexBuildContext<'_>,
        ) -> Result<Arc<dyn super::super::index::MemIndex>> {
            BTreeMemIndexPlugin.create(ctx)
        }
    }

    async fn id_v_dataset_with_zone_map_and_btree(uri: &str) -> Dataset {
        let mut dataset = id_v_dataset(uri, &[1, 2, 3]).await;
        for (column, kind, name) in [
            ("id", IndexType::ZoneMap, "id_zone_map"),
            ("v", IndexType::BTree, "v_btree"),
        ] {
            dataset
                .create_index(
                    &[column],
                    kind,
                    Some(name.to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
        }
        dataset
    }

    /// Maintaining every index skips one no plugin claims.
    #[tokio::test]
    async fn test_maintain_all_skips_an_index_no_plugin_claims() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_zone_map_and_btree(&uri).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        assert_eq!(
            writer.maintained_index_names().await,
            vec!["v_btree".to_string()]
        );
        writer.close().await.unwrap();
    }

    /// A named set is refused until a registered plugin claims each index.
    #[tokio::test]
    async fn test_a_named_set_is_validated_against_the_writers_plugins() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_zone_map_and_btree(&uri).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let named = Some(vec!["id_zone_map".to_string()]);

        let error = dataset
            .update_mem_wal_maintained_indexes(named.clone())
            .await
            .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error:?}"
        );
        assert!(error.to_string().contains("id_zone_map"), "{error}");

        let registry = MemIndexRegistry::default()
            .with_plugin(Arc::new(UnclaimedKindAsBTree(None)))
            .unwrap();
        dataset
            .update_mem_wal_maintained_indexes_with(named, &registry)
            .await
            .unwrap();

        let shard_id = Uuid::new_v4();
        let added = ShardWriterConfig::new(shard_id)
            .with_mem_index_plugin(Arc::new(UnclaimedKindAsBTree(None)))
            .unwrap();
        assert!(
            added
                .mem_index_registry
                .plugin_for_details_url("ZoneMapIndexDetails")
                .is_some()
        );
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .with_mem_index_registry(registry)
            .open()
            .await
            .unwrap();
        assert_eq!(
            writer.maintained_index_names().await,
            vec!["id_zone_map".to_string()]
        );
        writer.close().await.unwrap();
    }

    /// A plugin that resolves an index to other columns gets their field ids
    /// from the shard schema; a column the schema lacks skips the index under
    /// maintain-all and refuses a named set.
    #[tokio::test]
    async fn test_an_index_resolved_to_other_columns_takes_their_field_ids() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let dataset = id_v_dataset_with_zone_map_and_btree(&uri).await;
        let specs = |column: &'static str, on_unsupported: OnUnsupportedIndex| {
            let registry = MemIndexRegistry::default()
                .with_plugin(Arc::new(UnclaimedKindAsBTree(Some(column))))
                .unwrap();
            let dataset = &dataset;
            async move {
                build_index_specs(
                    dataset,
                    &["id_zone_map".to_string()],
                    &HashMap::new(),
                    &registry,
                    IndexResolution::Initialize,
                    on_unsupported,
                )
                .await
            }
        };

        let moved = specs("v", OnUnsupportedIndex::Reject).await.unwrap();
        assert_eq!(moved[0].columns, vec!["v".to_string()]);
        assert_eq!(
            moved[0].field_ids,
            vec![dataset.schema().field("v").unwrap().id]
        );

        assert!(
            specs("nope", OnUnsupportedIndex::Skip)
                .await
                .unwrap()
                .is_empty()
        );
        let error = specs("nope", OnUnsupportedIndex::Reject).await.unwrap_err();
        assert!(error.to_string().contains("'nope'"), "{error}");
    }

    /// [`dataset_with_vector_index`] with a MemWAL that maintains every index.
    async fn vector_table_maintaining_all(uri: &str) -> Dataset {
        let mut dataset = dataset_with_vector_index(uri, DataType::Float32).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        dataset
    }

    /// Settings of a type the plugin does not read stop the writer from
    /// opening; settings for a kind that reads none are ignored, and the index
    /// is still maintained.
    #[tokio::test]
    async fn test_an_index_override_is_checked_only_by_a_plugin_that_reads_one() {
        let tmp = tempfile::tempdir().unwrap();
        let mut dataset =
            vector_table_maintaining_all(&format!("{}/base", tmp.path().display())).await;
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();

        let Err(error) = dataset
            .mem_wal_writer_builder(shard_id)
            .with_index_override("vector_idx", 7u32)
            .open()
            .await
        else {
            panic!("the writer must not open");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("vector_idx"), "{error}");

        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .with_index_override("id_idx", 7u32)
            .open()
            .await
            .unwrap();
        assert!(
            writer
                .maintained_index_names()
                .await
                .contains(&"id_idx".to_string())
        );
        writer.close().await.unwrap();
    }

    /// An index named in both `hnsw_params` and `index_overrides` is refused.
    #[tokio::test]
    async fn test_an_index_overridden_twice_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let dataset = vector_table_maintaining_all(&format!("{}/base", tmp.path().display())).await;
        let shard_id = Uuid::new_v4();
        let Err(error) = dataset
            .mem_wal_writer_builder(shard_id)
            .with_options(WriterOptions {
                hnsw_params: HashMap::from([("vector_idx".into(), HnswBuildParams::default())]),
                ..Default::default()
            })
            .with_index_override("vector_idx", HnswBuildParams::default())
            .open()
            .await
        else {
            panic!("the writer must not open");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("vector_idx"), "{error}");
        assert!(error.to_string().contains("both"), "{error}");
    }

    /// A maintained set naming one index twice maintains it once.
    #[tokio::test]
    async fn test_an_index_named_twice_is_maintained_once() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset(&uri, &[1, 2]).await;
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["id_idx", "id_idx"])
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        assert_eq!(
            writer.maintained_index_names().await,
            vec!["id_idx".to_string()]
        );
        writer.close().await.unwrap();
    }

    /// `id` as the unenforced primary key, which the fresh-tier scan
    /// deduplicates on.
    fn primary_key_id() -> Field {
        Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
            LANCE_UNENFORCED_PRIMARY_KEY.to_string(),
            "true".to_string(),
        )]))
    }

    fn id_v_schema_with_primary_key() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            primary_key_id(),
            Field::new("v", DataType::Int32, true),
        ]))
    }

    async fn id_v_dataset_with_primary_key(uri: &str, ids: &[i32]) -> Dataset {
        let schema = id_v_schema_with_primary_key();
        let batch = id_v_batch(&schema, ids);
        Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap()
    }

    /// Redeclares the index `name` as carrying `carried`, in the suffix layout
    /// or keys-only.
    async fn declare_carried_column(
        dataset: &mut Dataset,
        name: &str,
        carried: &str,
        keys_only: bool,
    ) {
        let plain = dataset.load_indices_by_name(name).await.unwrap().remove(0);
        let carried = dataset.schema().field_id(carried).unwrap();
        let fields = if keys_only {
            plain.fields.clone()
        } else {
            [plain.fields.as_slice(), &[carried]].concat()
        };
        let covered = IndexMetadata {
            fields,
            covering_fields: vec![carried],
            ..plain.clone()
        };
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![covered],
                removed_indices: vec![plain],
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();
    }

    /// Writes `batch` through `writer` and flushes it, checks that the flushed
    /// generation carries `index_name`, and returns the ids that `filter`
    /// finds across the base table and the fresh tier.
    async fn flush_and_filter(
        uri: &str,
        dataset: &Dataset,
        writer: ShardWriter,
        batch: RecordBatch,
        index_name: &str,
        filter: &str,
    ) -> Vec<i32> {
        writer.put(vec![batch]).await.unwrap();
        writer.force_freeze_active().await.unwrap();
        writer.wait_for_flush_drain().await.unwrap();
        let manifest = writer.manifest().await.unwrap().unwrap();
        let dir_id = writer.config().dir_id.clone();
        writer.close().await.unwrap();
        let [sstable] = manifest.sstables.as_slice() else {
            panic!(
                "expected one flushed generation, got {:?}",
                manifest.sstables
            );
        };
        let generation = Dataset::open(&sstable_uri(
            uri,
            &dir_id,
            &manifest.shard_id,
            &sstable.path,
        ))
        .await
        .unwrap();
        assert!(
            generation
                .load_indices()
                .await
                .unwrap()
                .iter()
                .any(|index| index.name == index_name),
            "the flushed generation must carry '{index_name}'"
        );
        let snapshot = ShardSnapshot::new(manifest.shard_id)
            .with_current_generation(manifest.current_generation)
            .with_sstable(sstable.generation, sstable.path.clone());
        let batches: Vec<RecordBatch> = LsmScanner::new(
            Arc::new(dataset.clone()),
            vec![snapshot],
            vec!["id".to_string()],
        )
        .with_mem_wal_dir_id(dir_id)
        .filter(filter)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect();
        ids.sort_unstable();
        ids
    }

    #[rstest]
    #[case::suffix(false)]
    #[case::keys_only(true)]
    #[tokio::test]
    async fn test_a_covered_btree_is_maintained_in_either_layout(#[case] keys_only: bool) {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        dataset
            .create_index(
                &["v"],
                IndexType::BTree,
                Some("v_btree".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        declare_carried_column(&mut dataset, "v_btree", "id", keys_only).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        assert_eq!(
            writer.maintained_index_names().await,
            vec!["v_btree".to_string()]
        );
        let batch = id_v_batch(&id_v_schema_with_primary_key(), &[10, 11, 12]);
        let ids = flush_and_filter(&uri, &dataset, writer, batch, "v_btree", "v >= 100").await;

        assert_eq!(ids, vec![10, 11, 12]);
    }

    #[rstest]
    #[case::suffix(false)]
    #[case::keys_only(true)]
    #[tokio::test]
    async fn test_a_covered_full_text_index_is_maintained_in_either_layout(
        #[case] keys_only: bool,
    ) {
        let schema = Arc::new(ArrowSchema::new(vec![
            primary_key_id(),
            Field::new("text", DataType::Utf8, true),
        ]));
        let rows = |ids: &[i32], words: &[&str]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(ids.to_vec())),
                    Arc::new(StringArray::from(words.to_vec())),
                ],
            )
            .unwrap()
        };
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(rows(&[1, 2], &["alpha", "beta"]))], schema.clone()),
            &uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        declare_carried_column(&mut dataset, "text_fts", "id", keys_only).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();

        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        assert_eq!(
            writer.maintained_index_names().await,
            vec!["text_fts".to_string()]
        );
        let batch = rows(&[10, 11], &["alpha gamma", "delta"]);
        let ids = flush_and_filter(&uri, &dataset, writer, batch, "text_fts", "id >= 10").await;

        assert_eq!(ids, vec![10, 11]);
    }

    /// The writer opens while `v_btree` is in the suffix layout. Another
    /// session then commits a keys-only index, which sets the independent bit
    /// and stores `v_btree` keys-only.
    #[tokio::test]
    async fn test_a_writer_flushes_after_another_session_stores_its_index_keys_only() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        for (column, name) in [("v", "v_btree"), ("id", "id_btree")] {
            dataset
                .create_index(
                    &[column],
                    IndexType::BTree,
                    Some(name.to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
        }
        declare_carried_column(&mut dataset, "v_btree", "id", false).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["v_btree"])
            .execute()
            .await
            .unwrap();
        let shard_id = Uuid::new_v4();
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();

        let mut other_session = DatasetBuilder::from_uri(&uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        declare_carried_column(&mut other_session, "id_btree", "v", true).await;
        let covering = FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS;
        assert_eq!(
            other_session.manifest.reader_feature_flags & covering,
            covering
        );
        let v = other_session.schema().field_id("v").unwrap();
        let stored = other_session.load_indices_by_name("v_btree").await.unwrap();
        assert_eq!(stored[0].fields, vec![v]);

        let batch = id_v_batch(&id_v_schema_with_primary_key(), &[10, 11, 12]);
        let ids = flush_and_filter(&uri, &dataset, writer, batch, "v_btree", "v >= 100").await;

        assert_eq!(ids, vec![10, 11, 12]);
    }

    fn id_v_values_batch(rows: &[(i32, i32)]) -> RecordBatch {
        RecordBatch::try_new(
            id_v_schema_with_primary_key(),
            vec![
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.1))),
            ],
        )
        .unwrap()
    }

    /// Writes `rows` through a writer on `shard_id` and closes it, which
    /// flushes them to one new SSTable.
    async fn flush_shard(dataset: &Dataset, shard_id: Uuid, rows: &[(i32, i32)]) {
        let writer = dataset
            .mem_wal_writer_builder(shard_id)
            .open()
            .await
            .unwrap();
        writer.put(vec![id_v_values_batch(rows)]).await.unwrap();
        writer.close().await.unwrap();
    }

    async fn read_latest(uri: &str) -> Vec<(i32, i32)> {
        read_lsm(Arc::new(Dataset::open(uri).await.unwrap())).await
    }

    async fn read_lsm(reader: Arc<Dataset>) -> Vec<(i32, i32)> {
        let batches: Vec<RecordBatch> = LsmScanner::latest(reader)
            .await
            .unwrap()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut rows: Vec<(i32, i32)> = batches
            .iter()
            .flat_map(|batch| {
                let ids = batch["id"].as_primitive::<Int32Type>().clone();
                let vs = batch["v"].as_primitive::<Int32Type>().clone();
                (0..batch.num_rows())
                    .map(move |i| (ids.value(i), vs.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        rows.sort_unstable();
        rows
    }

    fn generations(snapshot: &ShardSnapshot) -> Vec<u64> {
        snapshot.sstables.iter().map(|s| s.generation).collect()
    }

    /// Folds `rows` into the base table the way a merge of `shard_id`'s
    /// SSTables does, recording the shard compacted through `generation`, and
    /// returns the dataset as of that commit.
    async fn compact_shard_through(
        dataset: &Dataset,
        dir_id: &str,
        shard_id: Uuid,
        generation: u64,
        rows: &[(i32, i32)],
    ) -> Dataset {
        use crate::dataset::write::merge_insert::{
            MergeInsertBuilder, WhenMatched, WhenNotMatched,
        };
        use lance_index::mem_wal::CompactedSsTable;

        let (merged, _) =
            MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".to_string()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::InsertAll)
                .mark_sstables_as_compacted(
                    dir_id,
                    vec![CompactedSsTable::new(shard_id, generation)],
                )
                .try_build()
                .unwrap()
                .execute_reader(Box::new(RecordBatchIterator::new(
                    vec![Ok(id_v_values_batch(rows))],
                    id_v_schema_with_primary_key(),
                )))
                .await
                .unwrap();
        Dataset::clone(&merged)
    }

    /// Asserts the per-shard read of `shard_id` is the entry the full snapshot
    /// carries for it, and returns it.
    async fn assert_shard_snapshot_is_full_entry(
        dataset: &Dataset,
        shard_id: Uuid,
    ) -> Option<ShardSnapshot> {
        let per_shard = dataset.mem_wal_shard_snapshot(shard_id).await.unwrap();
        let full = dataset.mem_wal_shard_snapshots().await.unwrap();
        let expected = full
            .into_iter()
            .find(|snapshot| snapshot.shard_id == shard_id);
        let fields = |snapshot: &ShardSnapshot| {
            (
                snapshot.shard_id,
                snapshot.spec_id,
                snapshot.current_generation,
                generations(snapshot),
                snapshot
                    .sstables
                    .iter()
                    .map(|sstable| sstable.path.clone())
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            per_shard.as_ref().map(fields),
            expected.as_ref().map(fields),
            "per-shard snapshot of {shard_id} differs from the full snapshot's entry"
        );
        per_shard
    }

    /// A reader that has only the table URI finds every shard's flushed
    /// SSTables and reads them over the base table, newest row per key.
    #[tokio::test]
    async fn test_mem_wal_shard_snapshots_find_every_flushed_shard() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;

        assert!(dataset.mem_wal_shard_snapshots().await.unwrap().is_empty());
        assert_eq!(read_latest(&uri).await, vec![(1, 10), (2, 20), (3, 30)]);

        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let (shard_a, shard_b) = {
            let mut ids = [Uuid::new_v4(), Uuid::new_v4()];
            ids.sort();
            (ids[0], ids[1])
        };
        flush_shard(&dataset, shard_a, &[(2, 200), (4, 400)]).await;
        flush_shard(&dataset, shard_a, &[(4, 401), (5, 500)]).await;
        flush_shard(&dataset, shard_b, &[(6, 600)]).await;

        // A shard directory a writer has not yet written a manifest into.
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        let stray = mem_wal_path(&dataset.branch_location().path, &dir_id)
            .join(Uuid::new_v4().to_string())
            .join("not_a_manifest");
        let store = dataset.storage(None).await.unwrap();
        store.put(&stray, b"x").await.unwrap();

        let reader = Dataset::open(&uri).await.unwrap();
        assert_eq!(
            reader.list_mem_wal_latest_shard_ids().await.unwrap().len(),
            3
        );
        let snapshots = reader.mem_wal_shard_snapshots().await.unwrap();
        let shards: Vec<Uuid> = snapshots.iter().map(|s| s.shard_id).collect();
        assert_eq!(shards, vec![shard_a, shard_b]);
        assert_eq!(generations(&snapshots[0]), vec![1, 2]);
        assert_eq!(generations(&snapshots[1]), vec![1]);
        assert_eq!(snapshots[0].current_generation, 3);

        assert_eq!(
            read_latest(&uri).await,
            vec![(1, 10), (2, 200), (3, 30), (4, 401), (5, 500), (6, 600)]
        );
    }

    /// An SSTable the base table records as compacted is left out, so a key
    /// the base table changed after the compaction is not shadowed by it.
    #[tokio::test]
    async fn test_mem_wal_shard_snapshots_skip_compacted_sstables() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        let shard_id = Uuid::new_v4();
        let gen1 = [(2, 200), (4, 400)];
        flush_shard(&dataset, shard_id, &gen1).await;
        flush_shard(&dataset, shard_id, &[(5, 500)]).await;

        // Compact generation 1, then delete one of its keys in the base table.
        let mut compacted = compact_shard_through(&dataset, &dir_id, shard_id, 1, &gen1).await;
        compacted.delete("id = 4").await.unwrap();

        // The version read before the compaction still needs generation 1.
        let snapshots = dataset.mem_wal_shard_snapshots().await.unwrap();
        assert_eq!(generations(&snapshots[0]), vec![1, 2]);

        let snapshots = compacted.mem_wal_shard_snapshots().await.unwrap();
        assert_eq!(snapshots.len(), 1);
        assert_eq!(generations(&snapshots[0]), vec![2]);
        assert_eq!(
            read_latest(&uri).await,
            vec![(1, 10), (2, 200), (3, 30), (5, 500)]
        );
    }

    /// At every stage of a merge the per-shard read is what filtering the full
    /// snapshot leaves for that shard: before any compaction, after the first
    /// generation is folded in, and after the last. A handle from before a
    /// compaction still lists what it retired, and one shard's compaction
    /// leaves another shard's count alone.
    #[tokio::test]
    async fn test_mem_wal_shard_snapshot_matches_full_snapshot_across_compaction() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        let (shard_a, shard_b) = {
            let mut ids = [Uuid::new_v4(), Uuid::new_v4()];
            ids.sort();
            (ids[0], ids[1])
        };
        let a_gen1 = [(2, 200), (4, 400)];
        let a_gen2 = [(7, 700)];
        flush_shard(&dataset, shard_a, &a_gen1).await;
        flush_shard(&dataset, shard_a, &a_gen2).await;
        flush_shard(&dataset, shard_b, &[(6, 600)]).await;

        // Nothing compacted: every flushed generation is still owed.
        let reader = Dataset::open(&uri).await.unwrap();
        let snapshot = assert_shard_snapshot_is_full_entry(&reader, shard_a)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![1, 2]);
        let snapshot = assert_shard_snapshot_is_full_entry(&reader, shard_b)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![1]);

        // Partial merge: generation 1 of shard A is in the base table, and
        // shard B is untouched.
        let partially_merged = compact_shard_through(&reader, &dir_id, shard_a, 1, &a_gen1).await;
        let snapshot = assert_shard_snapshot_is_full_entry(&partially_merged, shard_a)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![2]);
        let snapshot = assert_shard_snapshot_is_full_entry(&partially_merged, shard_b)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![1]);
        // The handle from before the compaction still owes generation 1.
        let snapshot = assert_shard_snapshot_is_full_entry(&reader, shard_a)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![1, 2]);

        // Full merge: shard A has nothing left to fold in, yet is still a
        // shard with a manifest.
        let fully_merged =
            compact_shard_through(&partially_merged, &dir_id, shard_a, 2, &a_gen2).await;
        let snapshot = assert_shard_snapshot_is_full_entry(&fully_merged, shard_a)
            .await
            .unwrap();
        assert!(snapshot.sstables.is_empty());

        // The manifest is read on every call, so a generation flushed after
        // the handle was opened is visible to that same handle, filtered by
        // the handle's compaction progress.
        flush_shard(&fully_merged, shard_a, &[(8, 800)]).await;
        let snapshot = assert_shard_snapshot_is_full_entry(&fully_merged, shard_a)
            .await
            .unwrap();
        assert_eq!(generations(&snapshot), vec![3]);
    }

    /// A shard with no manifest, or any shard of a dataset without MemWAL, is
    /// absent. A manifest that is present but cannot be decoded is an error,
    /// not an absent shard.
    #[tokio::test]
    async fn test_mem_wal_shard_snapshot_distinguishes_missing_and_unreadable() {
        use super::super::util::shard_manifest_path;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        assert!(
            dataset
                .mem_wal_shard_snapshot(Uuid::new_v4())
                .await
                .unwrap()
                .is_none()
        );

        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        assert!(
            dataset
                .mem_wal_shard_snapshot(Uuid::new_v4())
                .await
                .unwrap()
                .is_none()
        );

        // Every manifest version of a flushed shard, present but not decodable.
        let shard_id = Uuid::new_v4();
        flush_shard(&dataset, shard_id, &[(2, 200)]).await;
        let store = dataset.storage(None).await.unwrap();
        let manifest_dir = shard_manifest_path(&dataset.branch_location().path, &dir_id, &shard_id);
        let mut listing = store.list(Some(&manifest_dir));
        while let Some(meta) = listing.next().await {
            let meta = meta.unwrap();
            if meta
                .location
                .filename()
                .is_some_and(|name| name.ends_with(".binpb"))
            {
                store.put(&meta.location, b"not a manifest").await.unwrap();
            }
        }
        let error = dataset.mem_wal_shard_snapshot(shard_id).await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("manifest"), "{error}");
    }

    /// The per-shard read touches only the shard asked for: unlike the full
    /// snapshot it never lists the MemWAL directory, and every request it
    /// makes under that directory is inside that shard's own directory.
    #[tokio::test]
    async fn test_mem_wal_shard_snapshot_reads_only_the_shard_asked_for() {
        use lance_io::storage::StorageParams;
        use lance_io::utils::tracking_store::IOTracker;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = id_v_dataset_with_primary_key(&uri, &[1, 2, 3]).await;
        dataset
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let dir_id = dataset
            .mem_wal_index_details()
            .await
            .unwrap()
            .unwrap()
            .dir_id;
        let (shard_a, shard_b) = {
            let mut ids = [Uuid::new_v4(), Uuid::new_v4()];
            ids.sort();
            (ids[0], ids[1])
        };
        flush_shard(&dataset, shard_a, &[(2, 200)]).await;
        flush_shard(&dataset, shard_b, &[(6, 600)]).await;

        let tracker = Arc::new(IOTracker::default());
        let reader = DatasetBuilder::from_uri(&uri)
            .with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let mem_wal_dir = mem_wal_path(&reader.branch_location().path, &dir_id);
        // With the trailing separator a match is on the directory, not on a
        // string prefix that another directory could share.
        let mem_wal_prefix = format!("{mem_wal_dir}/");
        let shard_a_prefix = format!("{mem_wal_prefix}{shard_a}/");

        // The detector sees a listing of the MemWAL directory when there is
        // one: the full snapshot enumerates the shards.
        tracker.incremental_stats();
        reader.mem_wal_shard_snapshots().await.unwrap();
        let full = tracker.incremental_stats();
        assert!(
            full.requests
                .iter()
                .any(|request| request.method == "list_with_delimiter"
                    && request.path == mem_wal_dir),
            "{full}"
        );

        tracker.incremental_stats();
        let snapshot = reader
            .mem_wal_shard_snapshot(shard_a)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(generations(&snapshot), vec![1]);
        let per_shard = tracker.incremental_stats();
        // The shard's own manifest was read, and nothing else under the
        // MemWAL directory was touched.
        let under_mem_wal: Vec<_> = per_shard
            .requests
            .iter()
            .filter(|request| request.path.as_ref().starts_with(mem_wal_prefix.as_str()))
            .collect();
        assert!(!under_mem_wal.is_empty(), "{per_shard}");
        assert!(
            under_mem_wal
                .iter()
                .all(|request| request.path.as_ref().starts_with(shard_a_prefix.as_str())),
            "{per_shard}"
        );
    }

    #[derive(Debug)]
    struct AllowAllBackpressure;

    #[async_trait]
    impl BackpressureController for AllowAllBackpressure {
        async fn maybe_apply_backpressure(
            &self,
            _shard: super::super::write::ShardMemory,
        ) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct FixedResidentIndex {
        columns: Vec<String>,
        reserved: usize,
    }

    #[async_trait]
    impl super::super::index::MemIndex for FixedResidentIndex {
        fn columns(&self) -> &[String] {
            &self.columns
        }

        fn can_answer(&self, _query: &dyn super::super::index::MemQuery) -> bool {
            false
        }

        fn insert(
            &self,
            _batch: &RecordBatch,
            _row_offset: super::super::index::RowPosition,
        ) -> Result<()> {
            Ok(())
        }

        fn resident_bytes(&self) -> usize {
            self.reserved
        }

        fn search(
            &self,
            _query: &dyn super::super::index::MemQuery,
            _ctx: &super::super::index::SearchContext,
        ) -> Result<Option<super::super::index::MemMatches>> {
            Ok(None)
        }

        async fn flush(
            &self,
            _ctx: &super::super::index::FlushContext<'_>,
        ) -> Result<super::super::index::FlushOutcome> {
            Ok(super::super::index::FlushOutcome::BuildFromGeneration)
        }
    }

    #[derive(Debug)]
    struct FixedResidentVectorPlugin(usize);

    #[async_trait]
    impl super::super::index::MemIndexPlugin for FixedResidentVectorPlugin {
        fn name(&self) -> &str {
            "FixedResidentVector"
        }

        fn details_message(&self) -> &str {
            "VectorIndexDetails"
        }

        fn flush_index_type(&self) -> IndexType {
            IndexType::IvfHnswSq
        }

        fn training_criteria(&self) -> lance_index::scalar::registry::TrainingCriteria {
            lance_index::scalar::registry::TrainingCriteria::new(
                lance_index::scalar::registry::TrainingOrdering::None,
            )
        }

        fn validate(&self, ctx: &super::super::index::MemIndexBuildContext<'_>) -> Result<()> {
            ctx.single_column().map(|_| ())
        }

        fn create(
            &self,
            ctx: &super::super::index::MemIndexBuildContext<'_>,
        ) -> Result<Arc<dyn super::super::index::MemIndex>> {
            Ok(Arc::new(FixedResidentIndex {
                columns: ctx.columns.to_vec(),
                reserved: self.0,
            }))
        }
    }

    /// Empty-memtable estimation matches `ShardWriter::memory().active_bytes()`
    /// across capacity sweeps, external backpressure, persisted dotted-name
    /// HNSW overrides, and preserves `open()`'s built-in ceiling check.
    #[tokio::test]
    async fn test_estimate_empty_memtable_reserved_bytes_parity_and_configs() {
        use crate::index::vector::VectorIndexParams;
        use arrow_array::Float32Array;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_linalg::distance::DistanceType;

        const ROWS: usize = 64;
        const DIM: i32 = 8;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());

        let pk_meta = HashMap::from([(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".into())]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(pk_meta),
            Field::new(
                "vec_a",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
                true,
            ),
            Field::new(
                "vec_b",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
                true,
            ),
        ]));
        let values: Vec<f32> = (0..ROWS * DIM as usize)
            .map(|i| ((i % 19) as f32) * 0.1 + 0.05)
            .collect();
        let fsl_a = arrow_array::FixedSizeListArray::try_new_from_values(
            Float32Array::from(values.clone()),
            DIM,
        )
        .unwrap();
        let fsl_b =
            arrow_array::FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM)
                .unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)),
                Arc::new(fsl_a),
                Arc::new(fsl_b),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], Arc::clone(&schema)),
            &uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["vec_a"],
                IndexType::Vector,
                Some("vec_idx".to_string()),
                &VectorIndexParams::ivf_flat(4, DistanceType::L2),
                true,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["vec_b"],
                IndexType::Vector,
                Some("vec_idx.sub".to_string()),
                &VectorIndexParams::ivf_flat(4, DistanceType::L2),
                true,
            )
            .await
            .unwrap();

        // Uninitialized dataset must be rejected.
        let uninit_err = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap_err();
        assert!(
            matches!(uninit_err, Error::InvalidInput { .. }),
            "{uninit_err:?}"
        );

        // Initialize with persisted HNSW override on `vec_idx` only (`vec_idx.sub` stays default).
        dataset
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["vec_idx", "vec_idx.sub"])
            .add_writer_config_default("hnsw.vec_idx.num_edges", "8")
            .execute()
            .await
            .unwrap();
        let dataset = Dataset::open(&uri).await.unwrap();

        // Independently vary `max_memtable_rows` and `max_memtable_batches`, with both
        // built-in and external backpressure controllers, and verify exact `active_bytes()` parity.
        let mut estimates = Vec::new();
        for (rows, batches, external_bp) in
            [(4_096, 16, false), (32_768, 16, false), (4_096, 256, true)]
        {
            let mut est_builder = dataset
                .mem_wal_writer_builder(Uuid::nil())
                .with_max_memtable_rows(rows)
                .with_max_memtable_batches(batches);
            let mut open_builder = dataset
                .mem_wal_writer_builder(Uuid::new_v4())
                .with_max_memtable_rows(rows)
                .with_max_memtable_batches(batches);
            if external_bp {
                let bp: Arc<dyn BackpressureController> = Arc::new(AllowAllBackpressure);
                est_builder = est_builder.with_backpressure(Arc::clone(&bp));
                open_builder = open_builder.with_backpressure(bp);
            }
            let estimated = est_builder
                .estimate_empty_memtable_reserved_bytes()
                .await
                .unwrap();
            let writer = open_builder.open().await.unwrap();
            assert_eq!(
                estimated,
                writer.memory().active_bytes(),
                "mismatch for rows={rows}, batches={batches}, external_bp={external_bp}"
            );
            writer.close().await.unwrap();
            estimates.push(estimated);
        }
        assert!(
            estimates[1] > estimates[0],
            "increasing max_memtable_rows must raise empty reservation ({} vs {})",
            estimates[1],
            estimates[0]
        );
        assert!(
            estimates[2] > estimates[0],
            "increasing max_memtable_batches must raise empty reservation ({} vs {})",
            estimates[2],
            estimates[0]
        );

        // Persisted m=8 on `vec_idx` allocates deeper HNSW levels than default m=16.
        let default_m16_est = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .with_max_memtable_rows(32_768)
            .with_max_memtable_batches(16)
            .with_options(WriterOptions {
                hnsw_params: HashMap::from([(
                    "vec_idx".into(),
                    HnswBuildParams::default().num_edges(16),
                )]),
                ..Default::default()
            })
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        assert!(
            estimates[1] > default_m16_est,
            "persisted m=8 HNSW must exceed default m=16 ({} vs {default_m16_est})",
            estimates[1]
        );

        // Invalid HNSW override fails closed identically to `open()`.
        let invalid_hnsw_err = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .with_options(WriterOptions {
                hnsw_params: HashMap::from([(
                    "vec_idx".into(),
                    HnswBuildParams::default().num_edges(0),
                )]),
                ..Default::default()
            })
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap_err();
        assert!(
            matches!(invalid_hnsw_err, Error::InvalidInput { .. }),
            "{invalid_hnsw_err:?}"
        );

        // Estimation succeeds even when `reserved + max_memtable_size > max_unflushed_memtable_bytes`,
        // while actual `open()` preserves its built-in ceiling rejection.
        let over_ceiling_est = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .with_max_memtable_rows(32_768)
            .with_max_memtable_batches(16)
            .with_max_memtable_size(1024)
            .with_max_unflushed_memtable_bytes(1024)
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        assert_eq!(over_ceiling_est, estimates[1]);
        let Err(open_ceiling_err) = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_max_memtable_rows(32_768)
            .with_max_memtable_batches(16)
            .with_max_memtable_size(1024)
            .with_max_unflushed_memtable_bytes(1024)
            .open()
            .await
        else {
            panic!("open() must still enforce built-in max_unflushed_memtable_bytes ceiling");
        };
        assert!(
            matches!(open_ceiling_err, Error::InvalidInput { .. })
                && open_ceiling_err
                    .to_string()
                    .contains("max_unflushed_memtable_bytes"),
            "{open_ceiling_err:?}"
        );
    }

    /// Custom `MemIndexPlugin` retained memory (e.g. base IVF centroids) and
    /// legacy `lance.index.VectorIndexDetails` package URLs match `open()`.
    #[tokio::test]
    async fn test_estimate_empty_memtable_reserved_bytes_custom_plugin_and_legacy_metadata() {
        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let mut dataset = vector_table_maintaining_all(&uri).await;

        // Custom vector plugin reporting 384 KiB of empty resident state (64 x 1536 F32 centroids).
        const RETAINED_CENTROIDS_BYTES: usize = 64 * 1536 * 4;
        let mut custom_registry = MemIndexRegistry::default();
        custom_registry
            .replace_plugin(Arc::new(FixedResidentVectorPlugin(
                RETAINED_CENTROIDS_BYTES,
            )))
            .unwrap();

        let custom_est = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .with_mem_index_registry(custom_registry.clone())
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        let custom_writer = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_mem_index_registry(custom_registry)
            .open()
            .await
            .unwrap();
        assert_eq!(custom_est, custom_writer.memory().active_bytes());
        assert!(
            custom_est
                >= super::super::memtable::pk_bloom_filter_bytes() + RETAINED_CENTROIDS_BYTES,
            "custom plugin empty reservation must be included ({custom_est})"
        );
        custom_writer.close().await.unwrap();

        // Rewrite `vector_idx` metadata to the legacy `lance.index.VectorIndexDetails` package URL.
        let current = dataset
            .load_indices_by_name("vector_idx")
            .await
            .unwrap()
            .remove(0);
        let legacy_details = current.index_details.as_ref().map(|any| {
            Arc::new(prost_types::Any {
                type_url: "type.googleapis.com/lance.index.VectorIndexDetails".to_string(),
                value: any.value.clone(),
            })
        });
        let legacy = IndexMetadata {
            index_details: legacy_details,
            ..current.clone()
        };
        let tx = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![legacy],
                removed_indices: vec![current],
            },
            None,
        );
        dataset
            .apply_commit(tx, &Default::default(), &Default::default())
            .await
            .unwrap();

        let legacy_est = dataset
            .mem_wal_writer_builder(Uuid::nil())
            .with_max_memtable_rows(8_192)
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        let legacy_writer = dataset
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_max_memtable_rows(8_192)
            .open()
            .await
            .unwrap();
        assert_eq!(legacy_est, legacy_writer.memory().active_bytes());
        assert!(
            legacy_est > super::super::memtable::pk_bloom_filter_bytes(),
            "legacy VectorIndexDetails must still reserve HNSW memory ({legacy_est})"
        );
        legacy_writer.close().await.unwrap();
    }

    /// WAL-only compatibility, dropped-index skipping under `IndexResolution::Open`,
    /// and fail-closed propagation of present-index resolution errors match `open()`.
    #[tokio::test]
    async fn test_estimate_empty_memtable_reserved_bytes_wal_only_dropped_and_unresolvable() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Valid WAL-only mode with zero maintained indexes returns 0.
        let wal_only_uri = format!("{}/wal_only", tmp.path().display());
        let mut wal_only_ds = id_v_dataset(&wal_only_uri, &[1, 2]).await;
        wal_only_ds
            .initialize_mem_wal()
            .unsharded()
            .execute()
            .await
            .unwrap();
        let est_zero = wal_only_ds
            .mem_wal_writer_builder(Uuid::nil())
            .with_enable_memtable(false)
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        assert_eq!(est_zero, 0);
        let wal_only_writer = wal_only_ds
            .mem_wal_writer_builder(Uuid::new_v4())
            .with_enable_memtable(false)
            .open()
            .await
            .unwrap();
        assert_eq!(wal_only_writer.memory().active_bytes(), 0);
        wal_only_writer.close().await.unwrap();

        // 2. Invalid WAL-only mode with maintained vector index fails closed like `open()`.
        let vec_uri = format!("{}/vec_wal_only", tmp.path().display());
        let mut vec_ds = dataset_with_vector_index(&vec_uri, DataType::Float32).await;
        vec_ds
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["vector_idx"])
            .execute()
            .await
            .unwrap();
        let wal_only_err = vec_ds
            .mem_wal_writer_builder(Uuid::nil())
            .with_enable_memtable(false)
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap_err();
        assert!(
            matches!(wal_only_err, Error::InvalidInput { .. })
                && wal_only_err.to_string().contains("enable_memtable"),
            "{wal_only_err:?}"
        );

        // 3. Present index whose metric cannot be resolved fails closed during plugin resolution.
        let broken_uri = format!("{}/broken_vec", tmp.path().display());
        let mut broken_ds = dataset_with_vector_index(&broken_uri, DataType::Float32).await;
        broken_ds
            .initialize_mem_wal()
            .unsharded()
            .maintained_indexes(["vector_idx"])
            .execute()
            .await
            .unwrap();
        let orig = broken_ds
            .load_indices_by_name("vector_idx")
            .await
            .unwrap()
            .remove(0);
        let unresolvable = IndexMetadata {
            uuid: Uuid::new_v4(),
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "/lance.index.pb.VectorIndexDetails".to_string(),
                value: Vec::new(),
            })),
            ..orig.clone()
        };
        let tx = Transaction::new(
            broken_ds.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![unresolvable],
                removed_indices: vec![orig],
            },
            None,
        );
        broken_ds
            .apply_commit(tx, &Default::default(), &Default::default())
            .await
            .unwrap();
        let resolve_err = broken_ds
            .mem_wal_writer_builder(Uuid::nil())
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap_err();
        assert!(
            matches!(resolve_err, Error::InvalidInput { .. }),
            "{resolve_err:?}"
        );

        // 4. Dropped index is deliberately skipped under `IndexResolution::Open`.
        vec_ds.drop_index("vector_idx").await.unwrap();
        let dropped_est = vec_ds
            .mem_wal_writer_builder(Uuid::nil())
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        let dropped_writer = vec_ds
            .mem_wal_writer_builder(Uuid::new_v4())
            .open()
            .await
            .unwrap();
        assert_eq!(dropped_est, dropped_writer.memory().active_bytes());
        assert_eq!(dropped_est, super::super::memtable::pk_bloom_filter_bytes());
        dropped_writer.close().await.unwrap();
    }

    /// Estimating emits zero storage write IOPS and never fences a live
    /// incumbent `ShardWriter`.
    #[tokio::test]
    async fn test_estimate_empty_memtable_reserved_bytes_read_only_never_fences_incumbent() {
        use arrow_array::Float32Array;
        use lance_arrow::FixedSizeListArrayExt;
        use lance_io::storage::StorageParams;
        use lance_io::utils::tracking_store::IOTracker;

        let tmp = tempfile::tempdir().unwrap();
        let uri = format!("{}/base", tmp.path().display());
        let dataset = vector_table_maintaining_all(&uri).await;
        let shard_id = Uuid::new_v4();

        let incumbent = dataset
            .mem_wal_writer_builder(shard_id)
            .with_durable_write(true)
            .open()
            .await
            .unwrap();
        let make_batch = |id: i32| {
            let fsl = arrow_array::FixedSizeListArray::try_new_from_values(
                Float32Array::from(vec![id as f32, 1.0, 2.0, 3.0]),
                4,
            )
            .unwrap();
            RecordBatch::try_new(
                Arc::new(ArrowSchema::from(dataset.schema())),
                vec![Arc::new(Int32Array::from(vec![id])), Arc::new(fsl)],
            )
            .unwrap()
        };
        incumbent.put(vec![make_batch(1000)]).await.unwrap();

        let tracker = Arc::new(IOTracker::default());
        let observer = DatasetBuilder::from_uri(&uri)
            .with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        tracker.incremental_stats();

        let estimated = observer
            .mem_wal_writer_builder(shard_id)
            .estimate_empty_memtable_reserved_bytes()
            .await
            .unwrap();
        let io = tracker.incremental_stats();
        assert_eq!(io.write_iops, 0, "estimator must perform zero writes: {io}");
        assert_eq!(io.written_bytes, 0, "estimator must write zero bytes: {io}");
        assert!(estimated > super::super::memtable::pk_bloom_filter_bytes());

        // Live incumbent must remain unfenced and able to commit another durable write.
        incumbent.check_fenced().await.unwrap();
        incumbent.put(vec![make_batch(1001)]).await.unwrap();
        incumbent.close().await.unwrap();
    }
}
