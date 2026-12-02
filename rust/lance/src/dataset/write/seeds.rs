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

use arrow_schema::DataType;
use async_trait::async_trait;
use lance_core::Result;
use lance_core::datatypes::{Field, Schema};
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

use crate::index::scalar::zonemap::stored_null_bitmap_policy;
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
        let mut zone_maps: HashMap<i32, Vec<(bool, Option<u64>)>> = HashMap::new();
        for index in load_all_indices(&dataset)
            .await?
            .iter()
            .filter(|index| index_is_usable(index))
        {
            let Some(field_id) = index.keyed_field() else {
                continue;
            };
            let Some(field) = dataset
                .schema()
                .fields
                .iter()
                .find(|field| field.id == field_id)
            else {
                continue;
            };
            let Ok(details) = fetch_index_details(&dataset, &field.name, index).await else {
                continue;
            };
            if let Ok(zone_map) = details.to_msg::<pbold::ZoneMapIndexDetails>() {
                zone_maps
                    .entry(field_id)
                    .or_default()
                    .push((zone_map.use_seeds.unwrap_or(false), zone_map.rows_per_zone));
            }
        }
        Ok(zone_maps
            .into_iter()
            .filter_map(|(field_id, indices)| {
                seeded_rows_per_zone(indices).map(|rows_per_zone| (field_id, rows_per_zone))
            })
            .collect())
    }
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
        let Ok(index_details) = fetch_index_details(dataset, &field.name, index).await else {
            continue;
        };
        if let Ok(zone_map) = index_details.to_msg::<pbold::ZoneMapIndexDetails>() {
            // Seeds follow the index's configuration: its zone size from
            // the details and its null-position policy from the index
            // file (one cached footer read; see `stored_null_bitmap_policy`).
            if !zone_map.use_seeds.unwrap_or(false) {
                continue;
            }
            let Some(rows_per_zone) = zone_map.rows_per_zone else {
                continue;
            };
            // The policy is optional metadata: a segment that cannot be read
            // right now costs this file its seed for that index, never the
            // write itself.
            let positions = match stored_null_bitmap_policy(dataset, index).await {
                Ok(positions) => positions,
                Err(err) => {
                    log::warn!(
                        "column {}: zone map {} could not be read ({err}); no zone map \
                         seed is written for it in this file",
                        field.name,
                        index.name
                    );
                    continue;
                }
            };
            zone_map_columns.entry(field_id).or_default().push((
                index.name.clone(),
                rows_per_zone,
                positions,
            ));
            continue;
        }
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
    matches!(
        field.data_type(),
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::FixedSizeBinary(_)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
    )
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
}
