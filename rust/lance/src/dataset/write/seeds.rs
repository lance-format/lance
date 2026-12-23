// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Write seed selection for Lance datasets.
//!
//! Columns with a seeded index get the seeds that index asks for. Columns
//! without one get seeds only when the dataset config asks for them
//! ([`ZoneWriteSeedsConfig`]):
//!
//! - `lance.zone_write_seeds.enabled`: `"true"` collects a zone map seed for
//!   every top-level column of a candidate scalar type that no seeded
//!   ZoneMap index covers, so a ZoneMap index created later can be built
//!   from seeds instead of scanning. Nested, vector, dictionary,
//!   extension and blob columns are never seeded by the config. Absent
//!   or `"false"` disables this. An index build reads these seeds only when
//!   the index uses seeds; without an explicit `use_seeds`, that defaults to
//!   `false` for fixed-width types of 8 bytes or less and `true` otherwise.
//! - `lance.zone_write_seeds.rows_per_zone`: rows per seed zone for those
//!   columns, an integer in `1..=u32::MAX`. Absent, it is
//!   [`ROWS_PER_ZONE_DEFAULT`](lance_table::format::index_seed::ROWS_PER_ZONE_DEFAULT).
//! - `lance.zone_write_seeds.store_null_bitmap`: whether those seeds record
//!   null positions, so they can serve a ZoneMap index with
//!   `store_null_bitmap = true` (the index default). Absent or `"true"`,
//!   they do; `"false"` records none, and the seeds then only serve indices
//!   that store no null bitmap.
//!
//! Setting any of these keys to an invalid value is rejected by the commit
//! that sets it. Other keys under `lance.zone_write_seeds.` are not validated.
//!
//! These keys only choose which columns are seeded. The seed format follows
//! `lance.zone_write_seeds.version` exactly as for index-requested seeds:
//! enabling collection never sets `FLAG_ZONE_WRITE_SEEDS`, and a table that
//! has not opted into version 1 writes version 0 seeds.
//!
//! A column with a seeded ZoneMap index keeps following that index's
//! `rows_per_zone` and null-position policy. When a seeded index's
//! requirements cannot be resolved for a file (its details or stored
//! null-bitmap policy cannot be read), the column falls back to the
//! configured seed if the setting is on.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::stream::{self, StreamExt};
use lance_core::Result;
use lance_core::datatypes::{Field, Schema};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_index::pbold;
use lance_index::scalar::zonemap::{ZoneMapSeedVersion, ZoneMapSeedWriter};
use lance_table::feature_flags::write_v1_zone_write_seeds;
pub use lance_table::feature_flags::{
    ZONE_WRITE_SEEDS_ENABLED_KEY, ZONE_WRITE_SEEDS_ROWS_PER_ZONE_KEY,
    ZONE_WRITE_SEEDS_STORE_NULL_BITMAP_KEY, ZoneWriteSeedsConfig,
};
use lance_table::format::IndexMetadata;
use lance_table::format::index_seed::IndexSeedWriter;

use crate::dataset::index::IndexReadSchedulers;
use crate::index::scalar::zonemap::stored_null_bitmap_policy_with_schedulers;
use crate::index::scalar::{IndexDetails, fetch_index_details};
use crate::index::{loading::load_all_indices, segment::index_is_usable};
use crate::{Dataset, session::Session};
use lance_table_runtime::write::SeedCollector;
use lance_table_runtime::{Table, WriteSeedHook};

/// The unresolved same-column conflict is a configuration fact, so it is
/// reported once per process and at debug level afterwards.
static SEED_CONFLICT_WARNED: std::sync::Once = std::sync::Once::new();

/// Selects seed writers using Lance's scalar index registry.
pub struct LanceWriteSeedHook {
    session: Arc<Session>,
}

impl LanceWriteSeedHook {
    pub(crate) fn new(session: Arc<Session>) -> Self {
        Self { session }
    }
}

#[async_trait]
impl WriteSeedHook for LanceWriteSeedHook {
    async fn seed_writers(
        &self,
        table: &Table,
        _: ConcreteFileVersion,
        schema: &Schema,
    ) -> Result<Vec<Box<dyn IndexSeedWriter>>> {
        let dataset = Dataset::from_committed_table(table.clone(), self.session.clone());
        let indices = load_all_indices(&dataset).await?;
        let zone_map_seed_version = if write_v1_zone_write_seeds(table.manifest()) {
            ZoneMapSeedVersion::V1
        } else {
            ZoneMapSeedVersion::V0
        };
        let config = ZoneWriteSeedsConfig::from_config(&table.manifest().config);
        seed_writers_for(&dataset, &indices, schema, config, zone_map_seed_version).await
    }

    async fn index_rows_per_zone(&self, table: &Table) -> Result<HashMap<i32, u64>> {
        let dataset = Dataset::from_committed_table(table.clone(), self.session.clone());
        let indices = load_all_indices(&dataset).await?;
        Ok(index_rows_per_zone_for(&dataset, &indices).await)
    }
}

/// Compute the tightest `io_parallelism` across the distinct object stores
/// backing `indices`, resolving bases in traversal order.
///
/// Any base resolution error fails closed to `1` so metadata discovery never
/// aborts a write and cannot exceed a source store's `io_parallelism` if a
/// subsequent `open_index_store` retry succeeds.
async fn seed_metadata_concurrency(dataset: &Dataset, indices: &[&IndexMetadata]) -> usize {
    if indices.len() <= 1 {
        return 1;
    }
    let mut seen_bases = Vec::<Option<u32>>::new();
    let mut min_parallelism = usize::MAX;
    for idx in indices {
        if !seen_bases.contains(&idx.base_id) {
            seen_bases.push(idx.base_id);
            match dataset.object_store_for_index(idx).await {
                Ok(store) => {
                    min_parallelism = min_parallelism.min(store.io_parallelism().max(1));
                }
                Err(_) => return 1,
            }
        }
    }
    min_parallelism.min(indices.len()).max(1)
}

/// Resolves the finest seeded ZoneMap `rows_per_zone` per column across all
/// usable indices in `indices`, fetching index details with bounded concurrency.
async fn index_rows_per_zone_for(
    dataset: &Dataset,
    indices: &[IndexMetadata],
) -> HashMap<i32, u64> {
    let schema = dataset.schema();
    let mut candidates = Vec::new();
    for index in indices.iter().filter(|index| index_is_usable(index)) {
        let Some(field_id) = index.keyed_field() else {
            continue;
        };
        let Some(field) = schema.fields.iter().find(|field| field.id == field_id) else {
            continue;
        };
        candidates.push((index, field_id, field));
    }
    let candidate_indices: Vec<&IndexMetadata> =
        candidates.iter().map(|(idx, _, _)| *idx).collect();
    let concurrency = seed_metadata_concurrency(dataset, &candidate_indices).await;
    let mut futs = Vec::with_capacity(candidates.len());
    for (index, field_id, field) in candidates {
        futs.push(async move {
            let details = fetch_index_details(dataset, &field.name, index)
                .await
                .ok()?;
            let zone_map = details.to_msg::<pbold::ZoneMapIndexDetails>().ok()?;
            Some((
                field_id,
                zone_map.use_seeds.unwrap_or(false),
                zone_map.rows_per_zone,
            ))
        });
    }
    let mut resolved = stream::iter(futs).buffered(concurrency);

    let mut zone_maps: HashMap<i32, Vec<(bool, Option<u64>)>> = HashMap::new();
    while let Some(item) = resolved.next().await {
        if let Some((field_id, use_seeds, rows_per_zone)) = item {
            zone_maps
                .entry(field_id)
                .or_default()
                .push((use_seeds, rows_per_zone));
        }
    }
    zone_maps
        .into_iter()
        .filter_map(|(field_id, indices)| {
            seeded_rows_per_zone(indices).map(|rows_per_zone| (field_id, rows_per_zone))
        })
        .collect()
}

/// The seed zone size of one column, given each of its ZoneMap indices as
/// `(use_seeds, rows_per_zone)`.
///
/// Only seeded indices decide a column's seed zone size: an unseeded index
/// never reads seeds, so its zone size must not shape them. Several seeded
/// indices share one seed of the finest size, which serves every coarser
/// index through whole-record reuse, as the write path chooses it. An index
/// without `rows_per_zone` contributes nothing. `None` means no seeded index
/// decides the size, so the configured size applies.
fn seeded_rows_per_zone(indices: impl IntoIterator<Item = (bool, Option<u64>)>) -> Option<u64> {
    indices
        .into_iter()
        .filter(|(use_seeds, _)| *use_seeds)
        .filter_map(|(_, rows_per_zone)| rows_per_zone)
        .min()
}

pub async fn collect_write_seeds(
    version: ConcreteFileVersion,
    dataset: &Dataset,
    schema: &Schema,
) -> Result<SeedCollector> {
    let hook = LanceWriteSeedHook::new(dataset.session.clone());
    let table = dataset.table_view().to_table();
    SeedCollector::for_write(version, Some(&table), schema, Some(&hook)).await
}

/// The seed writers that the usable indices in `indices` request for the
/// top-level columns of `schema`, plus, when `config` is set, a zone map seed
/// of the configured size for every other column of a candidate scalar type.
/// Every zone map seed uses `zone_map_seed_version`.
///
/// When a seeded index's requirements cannot be resolved for a file (its
/// details or stored null-bitmap policy cannot be read), the column falls
/// back to the configured seed if the setting is on.
///
/// `dataset` resolves index details that are not inline in the metadata; it
/// only has to share its index store with `indices`.
async fn seed_writers_for(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    schema: &Schema,
    config: Option<ZoneWriteSeedsConfig>,
    zone_map_seed_version: ZoneMapSeedVersion,
) -> Result<Vec<Box<dyn IndexSeedWriter>>> {
    let mut writers: Vec<Box<dyn IndexSeedWriter>> = Vec::new();
    // Zone map requirements per column: every ZoneMap index on the column
    // that collects seeds, as (index name, rows_per_zone, null positions).
    let mut zone_map_columns: HashMap<i32, Vec<(String, u64, bool)>> = HashMap::new();
    let mut other_columns: HashSet<i32> = HashSet::new();
    enum ResolvedSeedIndex<'a> {
        ZoneMap {
            field_id: i32,
            field: &'a Field,
            index_name: &'a str,
            rows_per_zone: u64,
            positions: Result<bool>,
        },
        Other {
            field_id: i32,
            field: &'a Field,
            index_details: Arc<prost_types::Any>,
        },
    }

    let mut candidates = Vec::new();
    for index in indices.iter().filter(|index| index_is_usable(index)) {
        // A covered index lists its carried columns in `fields` too; the
        // seed writer keys on the single keyed column. System indices
        // commit no fields at all, so this also skips them.
        let Some(field_id) = index.keyed_field() else {
            continue;
        };
        // Seeds are collected for top-level columns of the file being
        // written. Batches are observed by column name, which is the field
        // path for a top-level field.
        let Some(field) = schema.fields.iter().find(|f| f.id == field_id) else {
            continue;
        };
        candidates.push((index, field_id, field));
    }
    let candidate_indices: Vec<&IndexMetadata> =
        candidates.iter().map(|(idx, _, _)| *idx).collect();
    let concurrency = seed_metadata_concurrency(dataset, &candidate_indices).await;
    let schedulers = IndexReadSchedulers::default();
    let schedulers = &schedulers;
    let mut futs = Vec::with_capacity(candidates.len());
    for (index, field_id, field) in candidates {
        futs.push(async move {
            let Ok(index_details) = fetch_index_details(dataset, &field.name, index).await else {
                return None;
            };
            if let Ok(zone_map) = index_details.to_msg::<pbold::ZoneMapIndexDetails>() {
                // Seeds follow the index's configuration: its zone size from
                // the details and its null-position policy from the index
                // file (one cached footer read; see `stored_null_bitmap_policy`).
                if !zone_map.use_seeds.unwrap_or(false) {
                    return None;
                }
                let rows_per_zone = zone_map.rows_per_zone?;
                // The policy is optional metadata: a segment that cannot be read
                // right now costs this file its seed for that index, never the
                // write itself.
                let positions =
                    stored_null_bitmap_policy_with_schedulers(dataset, index, schedulers).await;
                return Some(ResolvedSeedIndex::ZoneMap {
                    field_id,
                    field,
                    index_name: index.name.as_str(),
                    rows_per_zone,
                    positions,
                });
            }
            Some(ResolvedSeedIndex::Other {
                field_id,
                field,
                index_details,
            })
        });
    }
    let mut resolved = stream::iter(futs).buffered(concurrency);

    // Consume results in the original `indices` order so warning logs,
    // conflict handling, and `create_seed_writer` error order stay identical.
    while let Some(item) = resolved.next().await {
        let Some(item) = item else {
            continue;
        };
        match item {
            ResolvedSeedIndex::ZoneMap {
                field_id,
                field,
                index_name,
                rows_per_zone,
                positions,
            } => {
                let positions = match positions {
                    Ok(positions) => positions,
                    Err(err) => {
                        log::warn!(
                            "column {}: zone map {} could not be read ({err}); no zone map \
                             seed is written for it in this file",
                            field.name,
                            index_name
                        );
                        continue;
                    }
                };
                zone_map_columns.entry(field_id).or_default().push((
                    index_name.to_string(),
                    rows_per_zone,
                    positions,
                ));
            }
            ResolvedSeedIndex::Other {
                field_id,
                field,
                index_details,
            } => {
                let details = IndexDetails(index_details.clone());
                let Ok(plugin) = details.get_plugin() else {
                    continue;
                };
                if let Some(writer) = plugin
                    .create_seed_writer(&field.name, &field.data_type(), &index_details)
                    .await?
                {
                    other_columns.insert(field_id);
                    writers.push(writer);
                }
            }
        }
    }
    // A column served by a seeded index follows that index; the configured
    // size only applies to the rest.
    let config_columns: Vec<_> = config
        .map(|config| {
            schema
                .fields
                .iter()
                .filter(|field| {
                    !zone_map_columns.contains_key(&field.id)
                        && !other_columns.contains(&field.id)
                        && config_seed_supports(field)
                })
                .map(|field| (field, config.rows_per_zone, config.store_null_bitmap))
                .collect()
        })
        .unwrap_or_default();
    for (field_id, consumers) in zone_map_columns {
        let Some(field) = schema.fields.iter().find(|f| f.id == field_id) else {
            continue;
        };
        if other_columns.contains(&field_id) {
            // One seed key per column; a zone map and another plugin's
            // seed cannot both be served. Left unresolved rather than
            // guessing: the zone maps scan their new fragments.
            let message = format!(
                "column {} has a zone map and another seeded index: no zone map seed is written for it",
                field.name
            );
            if SEED_CONFLICT_WARNED.is_completed() {
                log::debug!("{message}");
            } else {
                SEED_CONFLICT_WARNED.call_once(|| log::warn!("{message}"));
            }
            continue;
        }
        // Several zone maps on one column share one seed: the finest zone
        // size serves every coarser index through whole-record reuse, and
        // positions are collected if any of them keeps a bitmap. Each
        // index still cuts its own zones by its own configuration.
        let Some(rows_per_zone) = consumers.iter().map(|c| c.1).min() else {
            continue;
        };
        let positions = consumers.iter().any(|c| c.2);
        if consumers
            .iter()
            .any(|c| c.1 != rows_per_zone || c.2 != positions)
        {
            log::info!(
                "column {}: zone maps {:?} share one seed of {rows_per_zone} rows per record{}",
                field.name,
                consumers.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(),
                if positions {
                    " with null positions"
                } else {
                    ""
                }
            );
        }
        writers.push(Box::new(
            ZoneMapSeedWriter::new(&field.name, rows_per_zone, field.data_type())?
                .with_version(zone_map_seed_version)
                .with_null_positions(positions),
        ));
    }
    // Configured seeds record null positions unless the config turns them
    // off, at either seed version. A column whose seed writer cannot be
    // constructed gets no configured seed; errors while observing batches or
    // finishing a seed still fail the write, as for index-requested seeds.
    for (field, rows_per_zone, positions) in config_columns {
        match ZoneMapSeedWriter::new(&field.name, rows_per_zone, field.data_type()) {
            Ok(writer) => writers.push(Box::new(
                writer
                    .with_version(zone_map_seed_version)
                    .with_null_positions(positions),
            )),
            Err(err) => log::debug!(
                "column {}: no configured zone write seed ({err})",
                field.name
            ),
        }
    }
    Ok(writers)
}

/// Whether the dataset config seeds `field`: flat columns of a candidate
/// scalar type only. The list is a conservative gate, not a guarantee about
/// collection cost. Blob and extension-typed columns are excluded because
/// the written values are not the column's logical values.
fn config_seed_supports(field: &Field) -> bool {
    if field.is_blob() || field.is_blob_v2() || field.extension_name().is_some() {
        return false;
    }
    ZoneMapSeedWriter::supports(&field.data_type())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use arrow_schema::DataType;
    use bytes::Bytes;
    use lance_index::scalar::zonemap::{ZoneMapSeedVersion, ZoneMapSeedWriter};
    use lance_table::feature_flags::FLAG_ZONE_WRITE_SEEDS;

    /// A seed format that needs no reader support.
    #[derive(Debug)]
    struct PlainSeedWriter;

    impl IndexSeedWriter for PlainSeedWriter {
        fn column_name(&self) -> &str {
            "plain"
        }

        fn observe_batch(&mut self, _values: &ArrayRef) -> Result<()> {
            Ok(())
        }

        fn finish(&mut self) -> Result<Option<Bytes>> {
            Ok(None)
        }

        fn schema_metadata_key(&self) -> String {
            "lance.seed.plain".to_string()
        }

        fn schema_metadata_value(&self, buf_index: u32) -> String {
            buf_index.to_string()
        }
    }

    #[rstest::rstest]
    #[case::boolean(DataType::Boolean, true)]
    #[case::int64(DataType::Int64, true)]
    #[case::uint8(DataType::UInt8, true)]
    #[case::float16(DataType::Float16, true)]
    #[case::date32(DataType::Date32, true)]
    #[case::time64(DataType::Time64(arrow_schema::TimeUnit::Nanosecond), true)]
    #[case::timestamp_tz(
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, Some("UTC".into())),
        true
    )]
    #[case::duration(DataType::Duration(arrow_schema::TimeUnit::Second), true)]
    #[case::utf8(DataType::Utf8, true)]
    #[case::large_binary(DataType::LargeBinary, true)]
    #[case::fixed_size_binary_narrow(DataType::FixedSizeBinary(4), true)]
    #[case::fixed_size_binary_wide(DataType::FixedSizeBinary(16), true)]
    #[case::decimal128(DataType::Decimal128(10, 2), true)]
    #[case::null(DataType::Null, false)]
    #[case::fixed_size_list(
        DataType::FixedSizeList(
            Arc::new(arrow_schema::Field::new("item", DataType::Float32, true)),
            4
        ),
        false
    )]
    #[case::list(
        DataType::List(Arc::new(arrow_schema::Field::new("item", DataType::Int32, true))),
        false
    )]
    #[case::struct_(
        DataType::Struct(vec![arrow_schema::Field::new("a", DataType::Int32, true)].into()),
        false
    )]
    #[case::dictionary(
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        false
    )]
    fn test_config_seed_supports_type(#[case] data_type: DataType, #[case] expected: bool) {
        let field = Field::try_from(&arrow_schema::Field::new("col", data_type, true)).unwrap();
        assert_eq!(config_seed_supports(&field), expected);
    }

    #[rstest::rstest]
    #[case::no_indices(vec![], None)]
    #[case::only_unseeded(vec![(false, Some(8))], None)]
    #[case::two_seeded(vec![(true, Some(8)), (true, Some(16))], Some(8))]
    #[case::seeded_and_unseeded_finer(vec![(true, Some(16)), (false, Some(8))], Some(16))]
    #[case::seeded_without_size(vec![(true, None)], None)]
    fn test_seeded_rows_per_zone(
        #[case] indices: Vec<(bool, Option<u64>)>,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(seeded_rows_per_zone(indices), expected);
    }

    #[test]
    fn test_config_seed_skips_blob_columns() {
        let blob_v2 = Field::try_from(&crate::blob::blob_field("blob", true)).unwrap();
        assert!(!config_seed_supports(&blob_v2));
        let legacy_blob = Field::try_from(
            &arrow_schema::Field::new("blob", DataType::LargeBinary, true).with_metadata(
                HashMap::from([(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string())]),
            ),
        )
        .unwrap();
        assert!(!config_seed_supports(&legacy_blob));
    }

    #[test]
    fn test_required_flags_follow_the_seed_format() {
        assert_eq!(PlainSeedWriter.required_feature_flags(), 0);
        let v0 = ZoneMapSeedWriter::new("val", 8, DataType::Int32)
            .unwrap()
            .with_version(ZoneMapSeedVersion::V0);
        assert_eq!(v0.required_feature_flags(), 0);

        let v1 = ZoneMapSeedWriter::new("val", 8, DataType::Int32)
            .unwrap()
            .with_version(ZoneMapSeedVersion::V1);
        assert_eq!(v1.required_feature_flags(), FLAG_ZONE_WRITE_SEEDS);
    }

    use std::fmt::{Display, Formatter};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use futures::stream::BoxStream;
    use lance_index::IndexType;
    use lance_index::scalar::BuiltinIndexType;
    use lance_index::scalar::ScalarIndexParams;
    use lance_index::scalar::zonemap::ZONEMAP_INDEX_FILENAME;
    use lance_io::object_store::ObjectStoreParams;
    use lance_io::storage::{
        BackendConfig, BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult,
        MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as ObjectPath,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
        Result as StorageResult, StorageBackend,
    };

    use crate::dataset::ReadParams;
    use crate::index::DatasetIndexExt;

    fn zone_map_params(
        rows_per_zone: u64,
        use_seeds: bool,
        store_null_bitmap: bool,
    ) -> ScalarIndexParams {
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(&serde_json::json!({
            "rows_per_zone": rows_per_zone,
            "use_seeds": use_seeds,
            "store_null_bitmap": store_null_bitmap,
        }))
    }

    #[derive(Debug)]
    struct ConcurrencyTrackingStore {
        inner: Arc<dyn StorageBackend>,
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        max_in_flight: Arc<AtomicUsize>,
        zonemap_gets: Arc<AtomicUsize>,
    }

    impl ConcurrencyTrackingStore {
        fn record_enter(&self, location: &ObjectPath) {
            if location.as_ref().ends_with(ZONEMAP_INDEX_FILENAME) {
                self.zonemap_gets.fetch_add(1, Ordering::SeqCst);
                let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_in_flight.fetch_max(current, Ordering::SeqCst);
            }
        }

        fn record_exit(&self, location: &ObjectPath) {
            if location.as_ref().ends_with(ZONEMAP_INDEX_FILENAME) {
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    impl Display for ConcurrencyTrackingStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "ConcurrencyTrackingStore({})", self.inner)
        }
    }

    #[async_trait]
    impl StorageBackend for ConcurrencyTrackingStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> StorageResult<GetResult> {
            let is_zm = location.as_ref().ends_with(ZONEMAP_INDEX_FILENAME);
            if is_zm {
                self.record_enter(location);
                tokio::time::sleep(self.delay).await;
            }
            let res = self.inner.get_opts(location, options).await;
            if is_zm {
                self.record_exit(location);
            }
            res
        }

        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[std::ops::Range<u64>],
        ) -> StorageResult<Vec<bytes::Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<ObjectPath>>,
        ) -> BoxStream<'static, StorageResult<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: CopyOptions,
        ) -> StorageResult<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: RenameOptions,
        ) -> StorageResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct ConcurrencyTrackingWrapper {
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        max_in_flight: Arc<AtomicUsize>,
        zonemap_gets: Arc<AtomicUsize>,
    }

    impl BackendWrapper for ConcurrencyTrackingWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(ConcurrencyTrackingStore {
                inner: original,
                delay: self.delay,
                in_flight: self.in_flight.clone(),
                max_in_flight: self.max_in_flight.clone(),
                zonemap_gets: self.zonemap_gets.clone(),
            })
        }
    }

    async fn create_multi_col_dataset(uri: &str, num_cols: usize, rows: usize) -> Dataset {
        let mut fields: Vec<ArrowField> = (0..num_cols)
            .map(|i| ArrowField::new(format!("c{i}"), DataType::Int32, true))
            .collect();
        fields.push(ArrowField::new("s0", DataType::Utf8, true));
        let schema = Arc::new(ArrowSchema::new(fields));
        let mut arrays: Vec<ArrayRef> = (0..num_cols)
            .map(|i| {
                Arc::new(Int32Array::from_iter_values(
                    (0..rows).map(|r| (r + i) as i32),
                )) as ArrayRef
            })
            .collect();
        arrays.push(Arc::new(StringArray::from_iter_values(
            (0..rows).map(|r| format!("v{r}")),
        )));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(reader, uri, None).await.unwrap()
    }

    #[tokio::test]
    async fn test_seed_writers_for_multi_column_and_multi_segment() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut ds = create_multi_col_dataset(uri, 4, 64).await;

        // c0: two seeded zone maps with different rows_per_zone and null bitmap policy
        ds.create_index(
            &["c0"],
            IndexType::ZoneMap,
            Some("zm_c0_coarse".into()),
            &zone_map_params(32, true, false),
            false,
        )
        .await
        .unwrap();
        ds.create_index(
            &["c0"],
            IndexType::ZoneMap,
            Some("zm_c0_fine".into()),
            &zone_map_params(8, true, true),
            false,
        )
        .await
        .unwrap();

        // c1: one seeded and one unseeded (finer) zone map — unseeded must not shape seed size
        ds.create_index(
            &["c1"],
            IndexType::ZoneMap,
            Some("zm_c1_seeded".into()),
            &zone_map_params(16, true, false),
            false,
        )
        .await
        .unwrap();
        ds.create_index(
            &["c1"],
            IndexType::ZoneMap,
            Some("zm_c1_unseeded".into()),
            &zone_map_params(4, false, true),
            false,
        )
        .await
        .unwrap();

        // c2: only unseeded zone map — must not produce a seed writer
        ds.create_index(
            &["c2"],
            IndexType::ZoneMap,
            Some("zm_c2_unseeded".into()),
            &zone_map_params(8, false, true),
            false,
        )
        .await
        .unwrap();

        // Reopen fresh so metadata caches are cold.
        let ds = Dataset::open(uri).await.unwrap();
        let indices = load_all_indices(&ds).await.unwrap();

        let rows_per_zone = index_rows_per_zone_for(&ds, &indices).await;
        let c0_id = ds.schema().field("c0").unwrap().id;
        let c1_id = ds.schema().field("c1").unwrap().id;
        let c2_id = ds.schema().field("c2").unwrap().id;
        assert_eq!(rows_per_zone.get(&c0_id), Some(&8));
        assert_eq!(rows_per_zone.get(&c1_id), Some(&16));
        assert!(!rows_per_zone.contains_key(&c2_id));

        let writers = seed_writers_for(&ds, &indices, ds.schema(), None, ZoneMapSeedVersion::V1)
            .await
            .unwrap();
        let mut names: Vec<&str> = writers.iter().map(|w| w.column_name()).collect();
        names.sort_unstable();
        assert_eq!(names, vec!["c0", "c1"]);

        // With config enabled, c2 and c3 and s0 get fallback config seeds.
        let config = ZoneWriteSeedsConfig {
            rows_per_zone: 64,
            store_null_bitmap: true,
        };
        let writers = seed_writers_for(
            &ds,
            &indices,
            ds.schema(),
            Some(config),
            ZoneMapSeedVersion::V1,
        )
        .await
        .unwrap();
        let mut names: Vec<&str> = writers.iter().map(|w| w.column_name()).collect();
        names.sort_unstable();
        assert_eq!(names, vec!["c0", "c1", "c2", "c3", "s0"]);
    }

    #[tokio::test]
    async fn test_seed_writers_for_shallow_clone_respects_base_io_parallelism() {
        let source_dir = tempfile::tempdir().unwrap();
        let clone_dir = tempfile::tempdir().unwrap();
        let source_uri = source_dir.path().to_str().unwrap();
        let clone_uri = clone_dir.path().to_str().unwrap();

        let mut source = create_multi_col_dataset(source_uri, 2, 32).await;
        for i in 0..2 {
            let col = format!("c{i}");
            source
                .create_index(
                    &[col.as_str()],
                    IndexType::ZoneMap,
                    Some(format!("zm_c{i}")),
                    &zone_map_params(8, true, true),
                    false,
                )
                .await
                .unwrap();
        }
        let source_version = source.version_id();
        source
            .shallow_clone(clone_uri, source_version, None)
            .await
            .unwrap();

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let zonemap_gets = Arc::new(AtomicUsize::new(0));
        let wrapper = Arc::new(ConcurrencyTrackingWrapper {
            delay: Duration::from_millis(25),
            in_flight,
            max_in_flight: max_in_flight.clone(),
            zonemap_gets: zonemap_gets.clone(),
        });

        let main_params = ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(2),
                ..Default::default()
            }),
            ..Default::default()
        };
        let base_params = ObjectStoreParams {
            io_parallelism: Some(1),
            backend_wrappers: vec![wrapper.clone()],
            ..Default::default()
        };
        let clone = crate::dataset::builder::DatasetBuilder::from_uri(clone_uri)
            .with_read_params(main_params)
            .with_base_store_params(source_uri, base_params)
            .load()
            .await
            .unwrap();
        assert_eq!(clone.table_state.object_store.io_parallelism(), 2);

        let indices = load_all_indices(&clone).await.unwrap();
        let writers = seed_writers_for(
            &clone,
            &indices,
            clone.schema(),
            None,
            ZoneMapSeedVersion::V1,
        )
        .await
        .unwrap();
        assert_eq!(writers.len(), 2);
        let peak = max_in_flight.load(Ordering::SeqCst);
        let gets = zonemap_gets.load(Ordering::SeqCst);
        assert!(gets >= 2, "expected at least 2 zonemap gets, got {gets}");
        assert_eq!(
            peak, 1,
            "expected source base io_parallelism=1 to be respected, got peak {peak}"
        );

        // Also verify cold opens when optional `files` metadata is absent
        // (which triggers pre-scheduler `HEAD` / `size` calls on the source store).
        max_in_flight.store(0, Ordering::SeqCst);
        zonemap_gets.store(0, Ordering::SeqCst);
        let cold_clone = crate::dataset::builder::DatasetBuilder::from_uri(clone_uri)
            .with_read_params(ReadParams {
                store_options: Some(ObjectStoreParams {
                    io_parallelism: Some(2),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .with_base_store_params(
                source_uri,
                ObjectStoreParams {
                    io_parallelism: Some(1),
                    backend_wrappers: vec![wrapper],
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();
        let mut indices_without_files = (*indices).clone();
        for idx in &mut indices_without_files {
            idx.files = None;
        }
        let writers = seed_writers_for(
            &cold_clone,
            &indices_without_files,
            cold_clone.schema(),
            None,
            ZoneMapSeedVersion::V1,
        )
        .await
        .unwrap();
        assert_eq!(writers.len(), 2);
        let peak_no_files = max_in_flight.load(Ordering::SeqCst);
        let gets_no_files = zonemap_gets.load(Ordering::SeqCst);
        assert!(
            gets_no_files >= 2,
            "expected at least 2 zonemap requests without files metadata, got {gets_no_files}"
        );
        assert_eq!(
            peak_no_files, 1,
            "expected source base io_parallelism=1 to be respected without files metadata, got peak {peak_no_files}"
        );
    }

    #[tokio::test]
    async fn test_seed_writers_for_shallow_clone_transient_base_lookup_falls_back_to_serial() {
        use lance_io::object_store::{ObjectStoreProvider, ObjectStoreRegistry};
        use url::Url;

        #[derive(Debug)]
        struct FailOnceBaseProvider {
            inner: Arc<dyn ObjectStoreProvider>,
            target_url: Url,
            source_attempts: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl ObjectStoreProvider for FailOnceBaseProvider {
            async fn new_backend(
                &self,
                base_path: Url,
                params: &ObjectStoreParams,
            ) -> Result<BackendConfig> {
                let target_str = self.target_url.as_str();
                let base_str = base_path.as_str();
                if base_path.scheme() == "file"
                    && (base_str.trim_end_matches('/') == target_str.trim_end_matches('/')
                        || base_str.starts_with(target_str))
                {
                    let attempt = self.source_attempts.fetch_add(1, Ordering::SeqCst);
                    if attempt == 0 {
                        return Err(lance_core::Error::io(
                            "transient base store lookup failure".to_string(),
                        ));
                    }
                }
                self.inner.new_backend(base_path, params).await
            }
        }

        let source_root = tempfile::tempdir().unwrap();
        let source_path = source_root.path().join("base dataset");
        std::fs::create_dir_all(&source_path).unwrap();
        let target_url = Url::from_directory_path(&source_path)
            .expect("source path should convert to a file directory URL");
        assert!(
            target_url.as_str().contains("base%20dataset"),
            "expected percent-encoded space in target URL, got {target_url}"
        );
        let clone_dir = tempfile::tempdir().unwrap();
        let source_uri = source_path.to_str().unwrap();
        let clone_uri = clone_dir.path().to_str().unwrap();

        let mut source = create_multi_col_dataset(source_uri, 2, 32).await;
        for i in 0..2 {
            let col = format!("c{i}");
            source
                .create_index(
                    &[col.as_str()],
                    IndexType::ZoneMap,
                    Some(format!("zm_c{i}")),
                    &zone_map_params(8, true, true),
                    false,
                )
                .await
                .unwrap();
        }
        let source_version = source.version_id();
        source
            .shallow_clone(clone_uri, source_version, None)
            .await
            .unwrap();

        let registry = Arc::new(ObjectStoreRegistry::default());
        let file_provider = registry
            .get_provider("file")
            .expect("default registry should have file provider");
        let source_attempts = Arc::new(AtomicUsize::new(0));
        registry.insert(
            "file",
            Arc::new(FailOnceBaseProvider {
                inner: file_provider,
                target_url,
                source_attempts: source_attempts.clone(),
            }),
        );
        let session = Arc::new(Session::new(0, 0, registry));

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let zonemap_gets = Arc::new(AtomicUsize::new(0));
        let wrapper = Arc::new(ConcurrencyTrackingWrapper {
            delay: Duration::from_millis(25),
            in_flight,
            max_in_flight: max_in_flight.clone(),
            zonemap_gets: zonemap_gets.clone(),
        });

        let clone = crate::dataset::builder::DatasetBuilder::from_uri(clone_uri)
            .with_session(session)
            .with_read_params(ReadParams {
                store_options: Some(ObjectStoreParams {
                    io_parallelism: Some(2),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .with_base_store_params(
                source_uri,
                ObjectStoreParams {
                    io_parallelism: Some(1),
                    backend_wrappers: vec![wrapper],
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();
        assert_eq!(clone.table_state.object_store.io_parallelism(), 2);

        let mut indices = (*load_all_indices(&clone).await.unwrap()).clone();
        for idx in &mut indices {
            idx.files = None;
        }
        let writers = seed_writers_for(
            &clone,
            &indices,
            clone.schema(),
            None,
            ZoneMapSeedVersion::V1,
        )
        .await
        .unwrap();
        assert_eq!(writers.len(), 2);
        let attempts = source_attempts.load(Ordering::SeqCst);
        assert!(
            attempts >= 2,
            "expected initial lookup to fail once and retry to succeed, got {attempts} attempts"
        );
        let gets = zonemap_gets.load(Ordering::SeqCst);
        assert!(
            gets >= 2,
            "expected at least 2 zonemap requests, got {gets}"
        );
        let peak = max_in_flight.load(Ordering::SeqCst);
        assert_eq!(
            peak, 1,
            "expected source base io_parallelism=1 after transient lookup failure, got peak {peak}"
        );
    }

    #[tokio::test]
    async fn test_seed_writers_for_respects_io_parallelism_bound() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut ds = create_multi_col_dataset(uri, 6, 32).await;
        for i in 0..6 {
            let col = format!("c{i}");
            ds.create_index(
                &[col.as_str()],
                IndexType::ZoneMap,
                Some(format!("zm_c{i}")),
                &zone_map_params(8, true, true),
                false,
            )
            .await
            .unwrap();
        }

        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let zonemap_gets = Arc::new(AtomicUsize::new(0));
        let wrapper = Arc::new(ConcurrencyTrackingWrapper {
            delay: Duration::from_millis(25),
            in_flight: in_flight.clone(),
            max_in_flight: max_in_flight.clone(),
            zonemap_gets: zonemap_gets.clone(),
        });

        let io_limit = 2;
        let read_params = ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(io_limit),
                backend_wrappers: vec![wrapper],
                ..Default::default()
            }),
            ..Default::default()
        };
        let ds = crate::dataset::builder::DatasetBuilder::from_uri(uri)
            .with_read_params(read_params)
            .load()
            .await
            .unwrap();
        assert_eq!(ds.table_state.object_store.io_parallelism(), io_limit);

        let indices = load_all_indices(&ds).await.unwrap();
        let writers = seed_writers_for(&ds, &indices, ds.schema(), None, ZoneMapSeedVersion::V1)
            .await
            .unwrap();
        assert_eq!(writers.len(), 6);
        let peak = max_in_flight.load(Ordering::SeqCst);
        let gets = zonemap_gets.load(Ordering::SeqCst);
        assert!(gets >= 6, "expected at least 6 zonemap gets, got {gets}");
        assert!(
            (2..=io_limit).contains(&peak),
            "expected bounded concurrency in [2, {io_limit}], got {peak}"
        );
    }

    #[tokio::test]
    async fn test_index_rows_per_zone_for_skips_unusable_without_details() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut ds = create_multi_col_dataset(uri, 2, 32).await;
        ds.create_index(
            &["c0"],
            IndexType::ZoneMap,
            Some("zm_c0".into()),
            &zone_map_params(16, true, true),
            false,
        )
        .await
        .unwrap();
        ds.create_index(
            &["c1"],
            IndexType::ZoneMap,
            Some("zm_c1".into()),
            &zone_map_params(8, true, true),
            false,
        )
        .await
        .unwrap();

        let ds = Dataset::open(uri).await.unwrap();
        let mut indices = (*load_all_indices(&ds).await.unwrap()).clone();
        // Dropping `index_details` on a V1 segment causes `index_is_usable`
        // to filter it out before `fetch_index_details` is called.
        if let Some(c1_idx) = indices.iter_mut().find(|i| i.name == "zm_c1") {
            c1_idx.index_details = None;
        }
        let rows_per_zone = index_rows_per_zone_for(&ds, &indices).await;
        let c0_id = ds.schema().field("c0").unwrap().id;
        let c1_id = ds.schema().field("c1").unwrap().id;
        assert_eq!(rows_per_zone.get(&c0_id), Some(&16));
        assert!(!rows_per_zone.contains_key(&c1_id));
    }

    fn assert_send<F: std::future::Future + Send>(_fut: F) {}

    #[test]
    fn test_seed_discovery_futures_are_send() {
        fn check<'a>(dataset: &'a Dataset, indices: &'a [IndexMetadata], schema: &'a Schema) {
            let _ = || {
                assert_send(index_rows_per_zone_for(dataset, indices));
                assert_send(seed_writers_for(
                    dataset,
                    indices,
                    schema,
                    None,
                    ZoneMapSeedVersion::V1,
                ));
            };
        }
        let _ = check;
    }
}
