// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental scans of fragment slices from a partial table state.

use std::sync::Arc;

use lance_core::ROW_OFFSET;
use lance_core::datatypes::Schema;
use lance_core::utils::address::RowAddress;
use lance_table::format::pb;
use lance_table::io::commit::ManifestNamingScheme;
use lance_table_runtime::fragment::trusted_manifest_physical_rows;
use prost::Message;
use roaring::RoaringBitmap;

use super::{
    AggregateExpr, DatasetRecordBatchStream, ExecutionStatsCallback, FragmentSlice,
    MaterializationStyle, Scanner,
};
#[cfg(feature = "substrait")]
use super::{AggregateSplitPlan, IndexSplitPolicy, SplitOptions};
use crate::dataset::builder::DatasetBuilder;
use crate::io::exec::Planner;
use crate::{Dataset, Error, Result};

const LANCE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Which columns a worker should defer until after filtering.
/// See [`PartialScanOptions`] for an example.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LateMaterialization {
    /// Fetch all columns early.
    None,
    /// Defer all columns where possible.
    All,
    /// Defer only these columns, identified by name in the encoded snapshot.
    Columns(Vec<String>),
}

impl LateMaterialization {
    fn resolve(&self, schema: &Schema) -> Result<MaterializationStyle> {
        match self {
            Self::None => Ok(MaterializationStyle::AllEarly),
            Self::All => Ok(MaterializationStyle::AllLate),
            Self::Columns(columns) => MaterializationStyle::all_early_except(columns, schema),
        }
    }
}

/// Worker-local settings for [`scan_partial_state_with_options`] and
/// [`execute_aggregate_split_from_partial_state`]. Unset fields
/// keep the scanner defaults. These settings are never serialized.
///
/// ```
/// use lance::dataset::scanner::{LateMaterialization, PartialScanOptions};
/// let options = PartialScanOptions {
///     batch_size: Some(1024),
///     late_materialization: Some(LateMaterialization::Columns(vec!["image".into()])),
///     ..Default::default()
/// };
/// ```
#[derive(Clone, Default)]
pub struct PartialScanOptions {
    /// Maximum rows per batch. See [`super::Scanner::batch_size`].
    pub batch_size: Option<usize>,
    /// Maximum concurrent batch decodes. See [`super::Scanner::batch_readahead`].
    pub batch_readahead: Option<usize>,
    /// Maximum concurrent fragment reads. See [`super::Scanner::fragment_readahead`].
    pub fragment_readahead: Option<usize>,
    /// Byte budget for the I/O buffer. See [`super::Scanner::io_buffer_size`].
    pub io_buffer_size: Option<u64>,
    /// Overrides the scanner's materialization heuristic.
    pub late_materialization: Option<LateMaterialization>,
    /// Receives execution statistics for this scan.
    pub scan_stats_callback: Option<ExecutionStatsCallback>,
}

#[derive(prost::Message)]
struct PartialState {
    /// An encoded `pb::Manifest` holding only the fragments the slices name.
    #[prost(bytes, tag = "1")]
    manifest: Vec<u8>,
    /// `(fragment_id, row_offset, row_count)` triples.
    #[prost(uint64, repeated, tag = "2")]
    slices: Vec<u64>,
    /// Whether the manifest file is named by [`ManifestNamingScheme::V2`].
    #[prost(bool, tag = "3")]
    v2_manifest_naming: bool,
    /// Encoded last, so any truncation fails decoding or the version check.
    #[prost(string, tag = "4")]
    lance_version: String,
}

#[cfg(feature = "substrait")]
pub(super) struct PartialAggregateContext {
    dataset: Arc<Dataset>,
    substrait_aggregate: bytes::Bytes,
    filter: Option<String>,
}

// Keep the serialized query and SQL literals out of the plan's debug output.
#[cfg(feature = "substrait")]
impl std::fmt::Debug for PartialAggregateContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PartialAggregateContext")
            .finish_non_exhaustive()
    }
}

// Use different tags from PartialState so a row scan cannot silently ignore
// the query. The required state comes last to detect truncated tasks.
#[cfg(feature = "substrait")]
#[derive(prost::Message)]
#[prost(skip_debug)]
struct PartialAggregateTask {
    #[prost(string, optional, tag = "10")]
    filter: Option<String>,
    #[prost(bytes = "bytes", tag = "11")]
    substrait_aggregate: bytes::Bytes,
    #[prost(bytes, tag = "12")]
    partial_state: Vec<u8>,
}

#[cfg(feature = "substrait")]
impl Dataset {
    /// Experimental: plan aggregate splits whose workers need no manifest read.
    /// The plan retains this snapshot, the original [Substrait aggregate](AggregateExpr::substrait)
    /// and the SQL filter for [serialization](AggregateSplitPlan::serialize_partial_aggregate_split).
    /// As in [`Scanner::plan_aggregate_splits_by_index`], index coverage can
    /// affect split boundaries. Workers apply the filter to the data directly.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::{IndexSplitPolicy, SplitOptions};
    /// # async fn example(dataset: &Dataset, aggregate: &[u8]) -> Result<()> {
    /// let plan = dataset.plan_partial_aggregate_splits(
    ///     aggregate, Some("price > 0"), &SplitOptions::default(), &IndexSplitPolicy::default(),
    /// ).await?;
    /// for i in 0..plan.splits().len() {
    ///     let task = plan.serialize_partial_aggregate_split(i)?;
    ///     // Send this task to a worker.
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn plan_partial_aggregate_splits(
        &self,
        substrait_aggregate: &[u8],
        filter: Option<&str>,
        options: &SplitOptions,
        policy: &IndexSplitPolicy,
    ) -> Result<AggregateSplitPlan> {
        self.ensure_published()?;
        if substrait_aggregate.is_empty() {
            return Err(Error::invalid_input(
                "substrait_aggregate must not be empty",
            ));
        }
        let mut scanner = self.scan();
        configure_partial_query(
            &mut scanner,
            filter,
            Some(AggregateExpr::substrait(substrait_aggregate)),
        )?;
        let mut plan = scanner
            .plan_aggregate_splits_by_index(options, policy)
            .await?;
        plan.partial_state = Some(Box::new(PartialAggregateContext {
            dataset: scanner.dataset,
            substrait_aggregate: bytes::Bytes::copy_from_slice(substrait_aggregate),
            filter: filter.map(str::to_owned),
        }));
        Ok(plan)
    }
}

#[cfg(feature = "substrait")]
impl AggregateSplitPlan {
    /// Encode one zero-based split for [`execute_partial_aggregate_split`].
    /// The opaque task is only valid for the same table and Lance build.
    /// See [`Dataset::plan_partial_aggregate_splits`] for an example.
    pub fn serialize_partial_aggregate_split(&self, split_index: usize) -> Result<Vec<u8>> {
        let context = self.partial_state.as_ref().ok_or_else(|| {
            Error::not_supported(
                "serializing aggregate tasks requires Dataset::plan_partial_aggregate_splits",
            )
        })?;
        let split = self.splits().get(split_index).ok_or_else(|| {
            Error::invalid_input(format!(
                "split_index={split_index} is out of bounds for {} aggregate splits",
                self.splits().len()
            ))
        })?;
        Ok(PartialAggregateTask {
            filter: context.filter.clone(),
            substrait_aggregate: context.substrait_aggregate.clone(),
            partial_state: context.dataset.serialize_partial_state(split)?,
        }
        .encode_to_vec())
    }
}

/// Experimental: run one [serialized aggregate split](AggregateSplitPlan::serialize_partial_aggregate_split).
/// Supply the original table URI, storage credentials and worker-local options.
/// The task supplies the snapshot, slices, SQL filter and aggregate.
/// Forward every batch to [`AggregateSplitPlan::merge`] exactly once.
///
/// ```
/// # use lance::Result;
/// # use lance::dataset::builder::DatasetBuilder;
/// # use lance::dataset::scanner::{PartialScanOptions, execute_partial_aggregate_split};
/// # async fn example(uri: &str, task: &[u8]) -> Result<()> {
/// let partials = execute_partial_aggregate_split(
///     DatasetBuilder::from_uri(uri), task, &PartialScanOptions::default(),
/// ).await?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "substrait")]
pub async fn execute_partial_aggregate_split(
    builder: DatasetBuilder,
    task: &[u8],
    options: &PartialScanOptions,
) -> Result<DatasetRecordBatchStream> {
    let task = PartialAggregateTask::decode(task).map_err(|error| {
        Error::invalid_input(format!(
            "cannot decode a partial aggregate task of {} bytes: {error}",
            task.len()
        ))
    })?;
    if task.substrait_aggregate.is_empty() || task.partial_state.is_empty() {
        return Err(Error::invalid_input(format!(
            "partial aggregate task requires nonempty substrait_aggregate and partial_state, got {} and {} bytes",
            task.substrait_aggregate.len(),
            task.partial_state.len()
        )));
    }
    execute_aggregate_split_from_partial_state(
        builder,
        &task.partial_state,
        AggregateExpr::substrait(task.substrait_aggregate),
        task.filter.as_deref(),
        options,
    )
    .await
}

impl Dataset {
    /// Experimental: encode the state that [`scan_partial_state`] needs to read
    /// `slices` of this snapshot, without the fragments the slices do not name.
    ///
    /// The bytes are opaque and valid only for the same Lance version. See
    /// [`scan_partial_state`] for the limits of this step.
    ///
    /// Returns [`Error::InvalidInput`] for a slice whose fragment is not in this
    /// snapshot, whose end overflows, or that ends past the fragment's trusted
    /// physical row count, which needs a manifest writer version. Without a
    /// trusted count, the worker checks the range.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::FragmentSlice;
    /// # fn example(dataset: &Dataset) -> Result<()> {
    /// let slices = [FragmentSlice { fragment_id: 0, row_offset: 0, row_count: 100 }];
    /// let state: Vec<u8> = dataset.serialize_partial_state(&slices)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn serialize_partial_state(&self, slices: &[FragmentSlice]) -> Result<Vec<u8>> {
        self.ensure_published()?;
        if !self.supports_physical_row_selection() {
            return Err(Error::not_supported(format!(
                "partial table state does not support the legacy (0.1) file format, dataset version {}",
                self.manifest.version
            )));
        }
        let version = self.manifest.version;
        for &FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        } in slices
        {
            let error = |reason: &str, physical_rows: Option<usize>| {
                let physical_row_count =
                    physical_rows.map_or_else(|| "unknown".to_string(), |rows| rows.to_string());
                Error::invalid_input(format!(
                    "fragment slice {reason}: fragment_id={fragment_id}, row_offset={row_offset}, row_count={row_count}, physical_row_count={physical_row_count}, dataset_version={version}"
                ))
            };
            let fragment = self
                .find_fragment(u64::from(fragment_id))
                .ok_or_else(|| error("references a fragment that is not present", None))?;
            let physical_rows = trusted_manifest_physical_rows(&self.manifest, fragment);
            let end = row_offset
                .checked_add(row_count)
                .ok_or_else(|| error("end overflow", physical_rows))?;
            // Without a trusted count, the worker reads one from a data file.
            if let Some(rows) = physical_rows
                && (end > rows as u64 || end > RowAddress::FRAGMENT_SIZE)
            {
                return Err(error("is outside fragment bounds", physical_rows));
            }
        }
        let fragment_ids = slices
            .iter()
            .map(|slice| slice.fragment_id)
            .collect::<RoaringBitmap>();
        let mut manifest = self.manifest.as_ref().clone();
        manifest.fragments = Arc::new(
            self.manifest
                .fragments
                .iter()
                .filter(|fragment| {
                    u32::try_from(fragment.id).is_ok_and(|id| fragment_ids.contains(id))
                })
                .cloned()
                .collect(),
        );
        // With an index section, a filtered scan reads the manifest file again.
        manifest.index_section = None;
        let state = PartialState {
            lance_version: LANCE_VERSION.to_string(),
            v2_manifest_naming: match self.manifest_location().naming_scheme {
                ManifestNamingScheme::V1 => false,
                ManifestNamingScheme::V2 => true,
            },
            manifest: pb::Manifest::from(&manifest).encode_to_vec(),
            slices: slices
                .iter()
                .flat_map(|slice| {
                    [
                        u64::from(slice.fragment_id),
                        slice.row_offset,
                        slice.row_count,
                    ]
                })
                .collect(),
        };
        Ok(state.encode_to_vec())
    }
}

/// Experimental: scan the fragment slices encoded by
/// [`Dataset::serialize_partial_state`] without loading the full manifest.
///
/// `builder` supplies the table URI, storage options and an optional session.
/// The output follows [`super::Scanner::project`], [`super::Scanner::filter`]
/// and [`super::Scanner::with_fragment_slices`].
///
/// Known limits:
///
/// - Filters do not use scalar indices.
/// - Tasks that share a session cache the metadata of data files, as full
///   opens of the table do. Deletion files, row ID sequences and the partial
///   manifest are not cached. Without a session, nothing is cached.
/// - The bytes are valid only for the same Lance version. They are not a
///   stable format.
/// - The caller is responsible for sending the bytes to the table they were
///   created from, as with [`DatasetBuilder::with_serialized_manifest`].
/// - `_rowoffset` counts rows in fragments outside the state, so it is
///   rejected in `columns` and `filter` with [`Error::NotSupported`].
///
/// ```
/// # use futures::TryStreamExt;
/// # use lance::{Dataset, Result};
/// # use lance::dataset::builder::DatasetBuilder;
/// # use lance::dataset::scanner::scan_partial_state;
/// # async fn example(uri: &str, state: &[u8]) -> Result<()> {
/// let stream = scan_partial_state(
///     DatasetBuilder::from_uri(uri),
///     state,
///     &["id", "score"],
///     Some("score >= 0.9"),
/// )
/// .await?;
/// let batches: Vec<_> = stream.try_collect().await?;
/// # Ok(())
/// # }
/// ```
pub async fn scan_partial_state<T: AsRef<str>>(
    builder: DatasetBuilder,
    state: &[u8],
    columns: &[T],
    filter: Option<&str>,
) -> Result<DatasetRecordBatchStream> {
    scan_partial_state_with_options(
        builder,
        state,
        columns,
        filter,
        &PartialScanOptions::default(),
    )
    .await
}

/// Experimental: run [`scan_partial_state`] with worker-local read options.
/// The same restrictions on the table, Lance version, projection and filter
/// apply. Column names in [`LateMaterialization::Columns`] are resolved against
/// the encoded snapshot's schema.
///
/// ```
/// # use lance::Result;
/// # use lance::dataset::builder::DatasetBuilder;
/// # use lance::dataset::scanner::{PartialScanOptions, scan_partial_state_with_options};
/// # async fn example(uri: &str, state: &[u8]) -> Result<()> {
/// let options = PartialScanOptions { batch_size: Some(1024), ..Default::default() };
/// let stream = scan_partial_state_with_options(
///     DatasetBuilder::from_uri(uri),
///     state,
///     &["image"],
///     Some("label = 2"),
///     &options,
/// )
/// .await?;
/// # Ok(())
/// # }
/// ```
pub async fn scan_partial_state_with_options<T: AsRef<str>>(
    builder: DatasetBuilder,
    state: &[u8],
    columns: &[T],
    filter: Option<&str>,
    options: &PartialScanOptions,
) -> Result<DatasetRecordBatchStream> {
    let (dataset, slices) = open_partial_state(builder, state).await?;
    let mut scanner = dataset.scan();
    scanner.project(columns)?;
    configure_partial_query(&mut scanner, filter, None)?;
    options.apply(&mut scanner)?;
    scanner.with_fragment_slices(&slices).await?;
    scanner.try_into_stream().await
}

/// Experimental: compute partial aggregate states without opening the table's
/// manifest file. Pass the same aggregate and SQL filter used to plan the
/// splits. The worker derives its input columns from those expressions.
///
/// Use [`Dataset::serialize_partial_state`] on the planning snapshot. The
/// restrictions of [`scan_partial_state`] apply, including the prohibition on
/// `_rowoffset` in any expression. For a row ID mask or scalar index lookups,
/// use [`Scanner::execute_aggregate_split`] on the full snapshot instead.
///
/// Send all batches to [`super::AggregateSplitPlan::merge`] exactly once.
/// Workers and coordinator must run the same build.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::builder::DatasetBuilder;
/// # use lance::dataset::scanner::{AggregateExpr, PartialScanOptions, SplitOptions,
/// #     execute_aggregate_split_from_partial_state};
/// # async fn example(dataset: &Dataset) -> Result<()> {
/// let aggregate = AggregateExpr::builder().avg("price").alias("mean").build();
/// let mut scan = dataset.scan();
/// scan.filter("price > 0")?.aggregate(aggregate.clone())?;
/// let plan = scan.plan_aggregate_splits(&SplitOptions::default()).await?;
/// for split in plan.splits() {
///     let state = dataset.serialize_partial_state(split)?;
///     let partials = execute_aggregate_split_from_partial_state(
///         DatasetBuilder::from_uri(dataset.uri()), &state, aggregate.clone(),
///         Some("price > 0"), &PartialScanOptions::default(),
///     ).await?;
///     // Forward this stream to the coordinator.
/// }
/// # Ok(())
/// # }
/// ```
pub async fn execute_aggregate_split_from_partial_state(
    builder: DatasetBuilder,
    state: &[u8],
    aggregate: AggregateExpr,
    filter: Option<&str>,
    options: &PartialScanOptions,
) -> Result<DatasetRecordBatchStream> {
    let (dataset, slices) = open_partial_state(builder, state).await?;
    let mut scanner = dataset.scan();
    scanner.use_scalar_index(false);
    configure_partial_query(&mut scanner, filter, Some(aggregate))?;
    options.apply(&mut scanner)?;
    // Only execute_aggregate_split should install the physical selection.
    scanner.execute_aggregate_split(&slices).await
}

async fn open_partial_state(
    builder: DatasetBuilder,
    state: &[u8],
) -> Result<(Dataset, Vec<FragmentSlice>)> {
    let state = PartialState::decode(state).map_err(|error| {
        Error::invalid_input(format!(
            "cannot decode a partial table state of {} bytes: {error}",
            state.len()
        ))
    })?;
    if state.lance_version != LANCE_VERSION {
        return Err(Error::invalid_input(format!(
            "partial table state was created by Lance {}, but this is Lance {LANCE_VERSION}",
            state.lance_version
        )));
    }
    let slices = state
        .slices
        .chunks(3)
        .map(|slice| match *slice {
            [fragment_id, row_offset, row_count] => Ok(FragmentSlice {
                fragment_id: u32::try_from(fragment_id).map_err(|_| {
                    Error::invalid_input(format!(
                        "partial table state has fragment_id={fragment_id}, which exceeds u32"
                    ))
                })?,
                row_offset,
                row_count,
            }),
            _ => Err(Error::invalid_input(format!(
                "partial table state has {} slice values, which is not a multiple of 3",
                state.slices.len()
            ))),
        })
        .collect::<Result<Vec<_>>>()?;

    let metadata_cache = builder
        .session
        .as_ref()
        .map(|session| session.metadata_cache().clone());
    let session = builder
        .session
        .clone()
        .unwrap_or_default()
        .with_cache_identity(None);
    let naming_scheme = if state.v2_manifest_naming {
        ManifestNamingScheme::V2
    } else {
        ManifestNamingScheme::V1
    };
    let mut dataset = builder
        .with_session(Arc::new(session))
        .with_pinned_serialized_manifest(&state.manifest, naming_scheme)?
        .load()
        .await?;
    // Only data file metadata uses the caller's cache: its keys name the store
    // and the object path, while other entries are scoped by the table URI alone.
    if let Some(cache) = metadata_cache {
        let cache = cache.for_dataset(&dataset.table_state.uri);
        dataset.table_state.metadata_cache = Arc::new(cache.data_files_only());
    }
    Ok((dataset, slices))
}

fn configure_partial_query(
    scanner: &mut Scanner,
    filter: Option<&str>,
    aggregate: Option<AggregateExpr>,
) -> Result<()> {
    if let Some(filter) = filter {
        scanner.filter(filter)?;
    }
    if let Some(aggregate) = aggregate {
        // Here the protobuf came from the caller, not a file in the dataset.
        scanner.aggregate(aggregate).map_err(|error| match error {
            Error::IO { source, .. } if source.is::<prost::DecodeError>() => {
                Error::invalid_input(format!("cannot decode substrait_aggregate: {source}"))
            }
            other => other,
        })?;
    }
    // Before constant folding, which can hide the column until planning.
    let filter_has_row_offset = scanner.get_raw_expr_filter()?.is_some_and(|filter| {
        Planner::column_names_in_expr(&filter)
            .iter()
            .any(|column| column == ROW_OFFSET)
    });
    let aggregate_has_row_offset = scanner.aggregate.as_ref().is_some_and(|aggregate| {
        aggregate
            .required_columns()
            .iter()
            .any(|column| column == ROW_OFFSET)
    });
    if scanner.projection_plan.must_add_row_offset
        || filter_has_row_offset
        || aggregate_has_row_offset
    {
        return Err(Error::not_supported(format!(
            "{ROW_OFFSET} is not supported when scanning a partial table state"
        )));
    }
    Ok(())
}

impl PartialScanOptions {
    fn apply(&self, scanner: &mut Scanner) -> Result<()> {
        if let Some(batch_size) = self.batch_size {
            scanner.batch_size(batch_size);
        }
        if let Some(batch_readahead) = self.batch_readahead {
            scanner.batch_readahead(batch_readahead);
        }
        if let Some(fragment_readahead) = self.fragment_readahead {
            scanner.fragment_readahead(fragment_readahead);
        }
        if let Some(io_buffer_size) = self.io_buffer_size {
            scanner.io_buffer_size(io_buffer_size);
        }
        if let Some(late_materialization) = &self.late_materialization {
            scanner.materialization_style(late_materialization.resolve(scanner.dataset.schema())?);
        }
        if let Some(callback) = &self.scan_stats_callback {
            scanner.scan_stats_callback(callback.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::RecordBatch;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int32Type, Int64Type};
    use arrow_select::concat::concat_batches;
    use datafusion::functions_aggregate::sum::sum;
    use datafusion::logical_expr::{ExprFunctionExt, col, lit};
    use futures::{StreamExt, TryStreamExt, stream};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datafusion::utils::SCALAR_INDEX_EVALUATIONS_METRIC;
    use lance_datagen::{array, gen_batch};
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;
    use lance_io::local::to_local_path;
    use lance_io::storage::StorageParams;
    use lance_io::stream::RecordBatchStream;
    use lance_io::utils::tracking_store::IOTracker;
    use rstest::rstest;

    use super::*;
    use crate::dataset::WriteParams;
    #[cfg(not(feature = "substrait"))]
    use crate::dataset::scanner::{AggregateSplitPlan, SplitOptions};
    use crate::index::DatasetIndexExt;
    use crate::session::Session;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    const FILTER: &str = "score >= 70 AND score < 250";

    /// Three 10-row fragments with `id` 12 deleted and a BTree on `score`,
    /// where `score` is `10 * id`.
    async fn fixture(stable_row_ids: bool) -> (TempStrDir, Dataset) {
        let dir = TempStrDir::default();
        let mut dataset = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("score", array::step_custom::<Int32Type>(0, 10))
            .into_dataset_with_params(
                &dir,
                FragmentCount::from(3),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_stable_row_ids: stable_row_ids,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset.delete("id = 12").await.unwrap();
        dataset
            .create_index(
                &["score"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        (dir, dataset)
    }

    fn slices(dataset: &Dataset) -> Vec<FragmentSlice> {
        dataset
            .get_fragments()
            .iter()
            .flat_map(|fragment| {
                let fragment_id = fragment.id() as u32;
                [(0, 4), (4, 6)].map(|(row_offset, row_count)| FragmentSlice {
                    fragment_id,
                    row_offset,
                    row_count,
                })
            })
            .collect()
    }

    fn ids(batches: &[RecordBatch]) -> Vec<i32> {
        let mut ids = batches
            .iter()
            .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids
    }

    async fn scan_ids(builder: DatasetBuilder, state: &[u8], filter: Option<&str>) -> Vec<i32> {
        let stream = scan_partial_state(builder, state, &["id", "score"], filter)
            .await
            .unwrap();
        ids(&stream.try_collect::<Vec<_>>().await.unwrap())
    }

    async fn full_scan_ids(dataset: &Dataset, filter: Option<&str>) -> Vec<i32> {
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        ids(&[scanner.try_into_batch().await.unwrap()])
    }

    async fn scan_error(dir: &str, state: &[u8], columns: &[&str], filter: Option<&str>) -> Error {
        match scan_partial_state(DatasetBuilder::from_uri(dir), state, columns, filter).await {
            Ok(_) => panic!("expected the partial scan to fail"),
            Err(error) => error,
        }
    }

    async fn merge_workers(
        plan: &AggregateSplitPlan,
        workers: Vec<DatasetRecordBatchStream>,
    ) -> RecordBatch {
        for worker in &workers {
            assert_eq!(worker.schema().fields(), plan.partial_schema().fields());
        }
        let results = plan.merge(stream::iter(workers).flatten()).unwrap();
        concat_batches(
            &results.schema(),
            &results.try_collect::<Vec<_>>().await.unwrap(),
        )
        .unwrap()
    }

    #[rstest]
    #[case::address_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn partial_aggregate_matches_full_snapshot(#[case] stable_row_ids: bool) {
        let (dir, dataset) = fixture(stable_row_ids).await;
        let aggregate = AggregateExpr::builder()
            .count_star()
            .alias("n")
            .sum("id")
            .alias("total")
            .avg("id")
            .alias("mean")
            .build();
        let mut scan = dataset.scan();
        scan.filter(FILTER)
            .unwrap()
            .aggregate(aggregate.clone())
            .unwrap();
        let plan = scan
            .plan_aggregate_splits(&SplitOptions {
                max_rows: Some(8),
                ..Default::default()
            })
            .await
            .unwrap();
        let session = Arc::new(Session::default());
        let mut workers = Vec::new();
        let options = PartialScanOptions::default();
        for split in plan.splits().iter().rev() {
            let state = dataset.serialize_partial_state(split).unwrap();
            let run = || {
                execute_aggregate_split_from_partial_state(
                    DatasetBuilder::from_uri(&dir).with_session(session.clone()),
                    &state,
                    aggregate.clone(),
                    Some(FILTER),
                    &options,
                )
            };
            let full = scan.execute_aggregate_split(split).await.unwrap();
            assert_eq!(
                merge_workers(&plan, vec![run().await.unwrap()]).await,
                merge_workers(&plan, vec![full]).await
            );
            workers.push(run().await.unwrap());
        }
        let merged = merge_workers(&plan, workers).await;
        assert_eq!(merged, scan.try_into_batch().await.unwrap());
        assert_eq!(merged["n"].as_primitive::<Int64Type>().value(0), 17);
        assert_eq!(merged["total"].as_primitive::<Int64Type>().value(0), 267);
        assert_eq!(
            merged["mean"].as_primitive::<Float64Type>().value(0),
            267.0 / 17.0
        );
    }

    #[rstest]
    #[case::address_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn partial_scans_return_full_scan_rows(#[case] stable_row_ids: bool) {
        let (dir, dataset) = fixture(stable_row_ids).await;
        for filter in [None, Some(FILTER)] {
            let mut ids = Vec::new();
            for slice in slices(&dataset) {
                let state = dataset.serialize_partial_state(&[slice]).unwrap();
                ids.extend(scan_ids(DatasetBuilder::from_uri(&dir), &state, filter).await);
            }
            ids.sort_unstable();
            assert_eq!(ids, full_scan_ids(&dataset, filter).await, "{filter:?}");
        }
    }

    #[tokio::test]
    async fn partial_scan_applies_worker_read_options() {
        let (dir, dataset) = fixture(false).await;
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        let reports = Arc::new(AtomicUsize::new(0));
        let reported = reports.clone();
        let options = PartialScanOptions {
            batch_size: Some(2),
            batch_readahead: Some(2),
            fragment_readahead: Some(1),
            io_buffer_size: Some(1 << 20),
            late_materialization: Some(LateMaterialization::Columns(vec!["id".into()])),
            scan_stats_callback: Some(Arc::new(move |_| {
                reported.fetch_add(1, Ordering::Relaxed);
            })),
        };
        let mut stream = scan_partial_state_with_options(
            DatasetBuilder::from_uri(&dir),
            &state,
            &["id"],
            Some(FILTER),
            &options,
        )
        .await
        .unwrap();
        let mut rows = 0;
        while let Some(batch) = stream.try_next().await.unwrap() {
            assert!(batch.num_rows() <= 2, "{}", batch.num_rows());
            rows += batch.num_rows();
        }
        assert_eq!(rows, full_scan_ids(&dataset, Some(FILTER)).await.len());
        assert_eq!(reports.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn filtered_partial_scan_does_not_read_manifest_file() {
        let (dir, dataset) = fixture(false).await;
        let version = dataset.version().version;
        dataset.tags().create("pinned", version).await.unwrap();
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        let manifest_path = to_local_path(&dataset.manifest_location().path);
        let manifest_len = std::fs::metadata(&manifest_path).unwrap().len() as usize;
        std::fs::write(&manifest_path, vec![0xFF; manifest_len]).unwrap();
        assert!(DatasetBuilder::from_uri(&dir).load().await.is_err());

        for builder in [
            DatasetBuilder::from_uri(&dir),
            DatasetBuilder::from_uri(&dir).with_tag("pinned"),
        ] {
            let ids = scan_ids(builder, &state, Some(FILTER)).await;
            assert_eq!(ids, (7..25).filter(|id| *id != 12).collect::<Vec<_>>());
        }
    }

    #[rstest]
    #[case::rows(false)]
    #[case::aggregate(true)]
    #[tokio::test]
    async fn filtered_partial_scan_sends_no_manifest_request(#[case] aggregate: bool) {
        let (_dir, mut dataset) = fixture(false).await;
        let version = dataset.version().version;
        let branch = dataset.create_branch("exp", version, None).await.unwrap();
        let expected = full_scan_ids(&dataset, Some(FILTER)).await;
        for source in [&dataset, &branch] {
            let state = source.serialize_partial_state(&slices(source)).unwrap();
            let tracker = Arc::new(IOTracker::default());
            let builder = DatasetBuilder::from_uri(source.uri()).with_store_params(StorageParams {
                backend_wrappers: vec![tracker.clone()],
                ..Default::default()
            });
            if aggregate {
                let count = AggregateExpr::builder().count_star().alias("n").build();
                let mut scan = source.scan();
                scan.filter(FILTER)
                    .unwrap()
                    .aggregate(count.clone())
                    .unwrap();
                let plan = scan
                    .plan_aggregate_splits(&SplitOptions::default())
                    .await
                    .unwrap();
                let evaluations = Arc::new(AtomicUsize::new(usize::MAX));
                let reported = evaluations.clone();
                let options = PartialScanOptions {
                    batch_size: Some(2),
                    scan_stats_callback: Some(Arc::new(move |stats| {
                        reported.store(
                            stats
                                .all_counts
                                .get(SCALAR_INDEX_EVALUATIONS_METRIC)
                                .copied()
                                .unwrap_or(0),
                            Ordering::Relaxed,
                        );
                    })),
                    ..Default::default()
                };
                let worker = execute_aggregate_split_from_partial_state(
                    builder,
                    &state,
                    count,
                    Some(FILTER),
                    &options,
                )
                .await
                .unwrap();
                let result = merge_workers(&plan, vec![worker]).await;
                assert_eq!(
                    result["n"].as_primitive::<Int64Type>().value(0),
                    expected.len() as i64
                );
                assert_eq!(evaluations.load(Ordering::Relaxed), 0);
            } else {
                assert_eq!(scan_ids(builder, &state, Some(FILTER)).await, expected);
            }
            let requests = tracker.stats().requests;
            assert!(
                requests.iter().any(|request| {
                    request.method != "head"
                        && request.path.as_ref().contains("data/")
                        && request.path.as_ref().ends_with(".lance")
                }),
                "{}: {requests:?}",
                source.uri()
            );
            assert!(
                requests
                    .iter()
                    .all(|request| !request.path.as_ref().contains("_versions/")),
                "{}: {requests:?}",
                source.uri()
            );
        }
    }

    #[rstest]
    #[case::v1_manifest_naming(false)]
    #[case::v2_manifest_naming(true)]
    #[tokio::test]
    async fn partial_scan_of_dictionary_column_without_manifest_file(
        #[case] v2_manifest_naming: bool,
    ) {
        let dir = TempStrDir::default();
        let dataset = gen_batch()
            .col("id", array::step::<Int32Type>())
            .col(
                "label",
                array::dict::<Int32Type>(array::cycle_utf8_literals(&["a", "b", "c"])),
            )
            .into_dataset_with_params(
                &dir,
                FragmentCount::from(3),
                FragmentRowCount::from(10),
                Some(WriteParams {
                    max_rows_per_file: 10,
                    enable_v2_manifest_paths: v2_manifest_naming,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        assert!(dataset.schema().has_dictionary_types());
        let expected = dataset.scan().try_into_batch().await.unwrap();
        let a_count = dataset
            .count_rows(Some("label = 'a'".into()))
            .await
            .unwrap();
        let count = AggregateExpr::builder().count_star().alias("n").build();
        let plan = dataset
            .scan()
            .filter("label = 'a'")
            .unwrap()
            .aggregate(count.clone())
            .unwrap()
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        std::fs::remove_file(to_local_path(&dataset.manifest_location().path)).unwrap();

        let stream = scan_partial_state(
            DatasetBuilder::from_uri(&dir),
            &state,
            &["id", "label"],
            None,
        )
        .await
        .unwrap();
        let batches = stream.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(
            concat_batches(&expected.schema(), &batches).unwrap(),
            expected
        );
        let worker = execute_aggregate_split_from_partial_state(
            DatasetBuilder::from_uri(&dir),
            &state,
            count,
            Some("label = 'a'"),
            &PartialScanOptions::default(),
        )
        .await
        .unwrap();
        let merged = merge_workers(&plan, vec![worker]).await;
        assert_eq!(
            merged["n"].as_primitive::<Int64Type>().value(0),
            a_count as i64
        );
    }

    #[tokio::test]
    async fn partial_scan_leaves_shared_session_intact() {
        let (dir, dataset) = fixture(false).await;
        let session = Arc::new(Session::default());
        let state = dataset
            .serialize_partial_state(&slices(&dataset)[..1])
            .unwrap();
        let builder = DatasetBuilder::from_uri(&dir).with_session(session.clone());
        scan_ids(builder, &state, Some(FILTER)).await;

        let full = DatasetBuilder::from_uri(&dir)
            .with_session(session)
            .with_version(dataset.version().version)
            .load()
            .await
            .unwrap();
        assert_eq!(full.load_indices().await.unwrap().len(), 1);
        assert_eq!(full.count_rows(None).await.unwrap(), 29);
    }

    #[tokio::test]
    async fn partial_scans_reuse_session_file_metadata() {
        let (dir, dataset) = fixture(false).await;
        // Both slices of fragment 0, which has no deletion file.
        let [head, tail] = slices(&dataset)[..2] else {
            unreachable!()
        };
        let tracker = Arc::new(IOTracker::default());
        let scan = async |session: &Arc<Session>, slice| {
            let state = dataset.serialize_partial_state(&[slice]).unwrap();
            // Below the data file size, metadata and pages are read separately.
            let builder = DatasetBuilder::from_uri(&dir)
                .with_session(session.clone())
                .with_store_params(StorageParams {
                    backend_wrappers: vec![tracker.clone()],
                    block_size: Some(64),
                    ..Default::default()
                });
            let ids = scan_ids(builder, &state, None).await;
            (ids, tracker.incremental_stats().requests)
        };
        let session = Arc::new(Session::default());
        let (cold_ids, cold) = scan(&session, head).await;
        let (warm_ids, warm) = scan(&session, head).await;
        assert_eq!(cold_ids, [0, 1, 2, 3]);
        assert_eq!(warm_ids, cold_ids);
        assert!(warm.len() < cold.len(), "{warm:?} >= {cold:?}");

        let (_, shared) = scan(&session, tail).await;
        let (_, fresh) = scan(&Arc::new(Session::default()), tail).await;
        assert!(shared.len() < fresh.len(), "{shared:?} >= {fresh:?}");

        // Fragment 1 has a deletion file, which every task reads again.
        for _ in 0..2 {
            let (ids, requests) = scan(&session, slices(&dataset)[2]).await;
            assert_eq!(ids, [10, 11, 13]);
            assert!(
                requests
                    .iter()
                    .any(|request| request.path.as_ref().contains("_deletions/")),
                "{requests:?}"
            );
        }
    }

    #[tokio::test]
    async fn partial_scan_after_full_open_returns_only_its_slices() {
        let (dir, dataset) = fixture(false).await;
        let session = Arc::new(Session::default());
        let full = DatasetBuilder::from_uri(&dir)
            .with_session(session.clone())
            .load()
            .await
            .unwrap();
        assert_eq!(full.load_indices().await.unwrap().len(), 1);
        assert_eq!(full_scan_ids(&full, Some(FILTER)).await.len(), 17);

        let state = dataset
            .serialize_partial_state(&slices(&dataset)[1..2])
            .unwrap();
        let builder = DatasetBuilder::from_uri(&dir).with_session(session);
        assert_eq!(scan_ids(builder, &state, Some(FILTER)).await, [7, 8, 9]);
    }

    #[rstest]
    #[case::address_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn partial_scan_keeps_its_version_after_newer_full_open(#[case] stable_row_ids: bool) {
        let (dir, mut dataset) = fixture(stable_row_ids).await;
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        let filters = [None, Some(FILTER)];
        let mut expected = Vec::new();
        for filter in filters {
            expected.push(full_scan_ids(&dataset, filter).await);
        }
        // Gives every fragment a newer deletion file.
        let deleted = [3, 13, 25];
        dataset.delete("id IN (3, 13, 25)").await.unwrap();

        let session = Arc::new(Session::default());
        let latest = DatasetBuilder::from_uri(&dir)
            .with_session(session.clone())
            .load()
            .await
            .unwrap();
        for (filter, expected) in filters.into_iter().zip(expected) {
            let newer = expected
                .iter()
                .copied()
                .filter(|id| !deleted.contains(id))
                .collect::<Vec<_>>();
            assert_eq!(full_scan_ids(&latest, filter).await, newer, "{filter:?}");
            let builder = DatasetBuilder::from_uri(&dir).with_session(session.clone());
            assert_eq!(
                scan_ids(builder, &state, filter).await,
                expected,
                "{filter:?}"
            );
        }
    }

    #[rstest]
    #[case::empty(&[], 0)]
    #[case::end(&[(10, 0)], 0)]
    #[case::deleted(&[(2, 1)], 0)]
    #[case::overlap(&[(3, 4), (0, 5), (3, 4), (9, 1)], 7)]
    #[tokio::test]
    async fn partial_count_uses_only_selected_rows(
        #[case] ranges: &[(u64, u64)],
        #[case] expected: i64,
    ) {
        let (dir, dataset) = fixture(false).await;
        let slices = ranges
            .iter()
            .map(|&(row_offset, row_count)| FragmentSlice {
                fragment_id: 1,
                row_offset,
                row_count,
            })
            .collect::<Vec<_>>();
        let state = dataset.serialize_partial_state(&slices).unwrap();
        // An output alias is not a reference to the full snapshot's row offset.
        let aggregate = AggregateExpr::builder()
            .count_star()
            .alias(ROW_OFFSET)
            .build();
        let plan = dataset
            .scan()
            .aggregate(aggregate.clone())
            .unwrap()
            .plan_aggregate_splits(&SplitOptions::default())
            .await
            .unwrap();
        let worker = execute_aggregate_split_from_partial_state(
            DatasetBuilder::from_uri(&dir),
            &state,
            aggregate,
            None,
            &PartialScanOptions::default(),
        )
        .await
        .unwrap();
        let merged = merge_workers(&plan, vec![worker]).await;
        assert_eq!(
            merged[ROW_OFFSET].as_primitive::<Int64Type>().value(0),
            expected
        );
    }

    #[tokio::test]
    async fn partial_aggregate_row_identifiers_stay_within_the_split() {
        let (dir, dataset) = fixture(true).await;
        let split = &slices(&dataset)[2..3];
        let state = dataset.serialize_partial_state(split).unwrap();
        let address = u64::from(RowAddress::first_row(1));
        for filter in [
            "_rowid IN (1, 10, 12, 13, 16)".to_string(),
            format!(
                "_rowaddr IN (1, {address}, {}, {}, {})",
                address + 2,
                address + 3,
                address + 6
            ),
        ] {
            let aggregate = AggregateExpr::builder().sum("id").alias("total").build();
            let mut scan = dataset.scan();
            scan.filter(&filter)
                .unwrap()
                .aggregate(aggregate.clone())
                .unwrap();
            let plan = scan
                .plan_aggregate_splits(&SplitOptions::default())
                .await
                .unwrap();
            let worker = execute_aggregate_split_from_partial_state(
                DatasetBuilder::from_uri(&dir),
                &state,
                aggregate,
                Some(&filter),
                &PartialScanOptions::default(),
            )
            .await
            .unwrap();
            let full = scan.execute_aggregate_split(split).await.unwrap();
            let merged = merge_workers(&plan, vec![worker]).await;
            assert_eq!(merged, merge_workers(&plan, vec![full]).await);
            assert_eq!(merged["total"].as_primitive::<Int64Type>().value(0), 23);
        }
    }

    #[tokio::test]
    async fn partial_aggregate_reports_missing_data_file() {
        let (dir, dataset) = fixture(false).await;
        let state = dataset
            .serialize_partial_state(&slices(&dataset)[..1])
            .unwrap();
        let file = &dataset.fragments()[0].files[0].path;
        std::fs::remove_file(to_local_path(&dataset.data_dir().child(file.as_str()))).unwrap();
        let read = async {
            let worker = execute_aggregate_split_from_partial_state(
                DatasetBuilder::from_uri(&dir),
                &state,
                AggregateExpr::builder().sum("id").build(),
                None,
                &PartialScanOptions::default(),
            )
            .await?;
            worker.try_collect::<Vec<_>>().await
        };
        let error = read.await.unwrap_err();
        // DataFusion can share the read error across consumers, exposing it
        // as an external error instead of unwrapping the storage error.
        assert!(
            error.is_not_found()
                || matches!(&error, Error::External { source } if source.to_string().contains("Not found:")),
            "{error}"
        );
        assert!(error.to_string().contains(file), "{error}");
    }

    #[tokio::test]
    async fn partial_aggregate_rejects_row_offset_references() {
        let (dir, dataset) = fixture(false).await;
        let state = dataset
            .serialize_partial_state(&slices(&dataset)[2..3])
            .unwrap();
        let filtered = sum(col("id"))
            .filter(col(ROW_OFFSET).gt(lit(1_u64)))
            .build()
            .unwrap();
        let ordered = sum(col("id"))
            .order_by(vec![col(ROW_OFFSET).sort(true, true)])
            .build()
            .unwrap();
        for (aggregate, filter) in [
            (
                AggregateExpr::builder().count_star().build(),
                Some("_rowoffset < 1 OR true"),
            ),
            (
                AggregateExpr::builder()
                    .group_by(ROW_OFFSET)
                    .count_star()
                    .build(),
                None,
            ),
            (AggregateExpr::builder().sum(ROW_OFFSET).build(), None),
            (AggregateExpr::datafusion(vec![], vec![filtered]), None),
            (AggregateExpr::datafusion(vec![], vec![ordered]), None),
        ] {
            let error = execute_aggregate_split_from_partial_state(
                DatasetBuilder::from_uri(&dir),
                &state,
                aggregate,
                filter,
                &PartialScanOptions::default(),
            )
            .await
            .err()
            .unwrap();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(error.to_string().contains(ROW_OFFSET), "{error}");
        }
    }

    #[tokio::test]
    async fn partial_scan_rejects_row_offset() {
        let (dir, dataset) = fixture(false).await;
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        for (columns, filter) in [
            (&["id", ROW_OFFSET][..], None),
            (&["id"][..], Some("_rowoffset < 3")),
            (&["id"][..], Some("_rowoffset < 1 OR true")),
        ] {
            let error = scan_error(&dir, &state, columns, filter).await;
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(error.to_string().contains(ROW_OFFSET), "{error}");
        }
    }

    #[tokio::test]
    async fn partial_scan_rejects_other_version_and_truncated_state() {
        let (dir, dataset) = fixture(false).await;
        let state = dataset.serialize_partial_state(&slices(&dataset)).unwrap();
        let mut other_version = PartialState::decode(state.as_slice()).unwrap();
        other_version.lance_version = "0.0.1".to_string();
        let other_version = other_version.encode_to_vec();
        let error = scan_error(&dir, &other_version, &["id"], None).await;
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("created by Lance 0.0.1"),
            "{error}"
        );
        // Every proper prefix, including those that end at a field boundary.
        for len in 0..state.len() {
            let error = scan_error(&dir, &state[..len], &["id"], None).await;
            assert!(
                matches!(error, Error::InvalidInput { .. }),
                "{len}: {error}"
            );
            assert!(
                error.to_string().contains("partial table state"),
                "{len}: {error}"
            );
        }
    }

    #[rstest]
    #[case::unknown_fragment(99, 0, 5, "not present", "unknown")]
    #[case::end_past_fragment(0, 5, 100, "outside fragment bounds", "10")]
    #[case::offset_past_fragment(0, 50, 5, "outside fragment bounds", "10")]
    #[case::overflowing_end(0, 1, u64::MAX, "end overflow", "10")]
    #[tokio::test]
    async fn serialize_partial_state_rejects_unreadable_slice(
        #[case] fragment_id: u32,
        #[case] row_offset: u64,
        #[case] row_count: u64,
        #[case] reason: &str,
        #[case] physical_row_count: &str,
    ) {
        let (_dir, dataset) = fixture(false).await;
        let valid = FragmentSlice {
            fragment_id: 1,
            row_offset: 0,
            row_count: 10,
        };
        let unreadable = FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        };
        let error = dataset
            .serialize_partial_state(&[valid, unreadable])
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains(reason), "{message}");
        let fields = format!(
            "fragment_id={fragment_id}, row_offset={row_offset}, row_count={row_count}, physical_row_count={physical_row_count}, dataset_version={}",
            dataset.version().version
        );
        assert!(message.contains(&fields), "{message}");
    }

    #[tokio::test]
    async fn partial_scan_of_empty_slices_returns_no_rows() {
        let (dir, dataset) = fixture(false).await;
        let empty_at_end = FragmentSlice {
            fragment_id: 0,
            row_offset: 10,
            row_count: 0,
        };
        for slices in [&[][..], &[empty_at_end]] {
            let state = dataset.serialize_partial_state(slices).unwrap();
            let ids = scan_ids(DatasetBuilder::from_uri(&dir), &state, None).await;
            assert!(ids.is_empty(), "{slices:?}: {ids:?}");
        }
    }

    #[tokio::test]
    async fn serialize_partial_state_leaves_bounds_to_worker_without_trusted_count() {
        let (dir, mut dataset) = fixture(false).await;
        Arc::make_mut(&mut dataset.manifest).writer_version = None;
        let past_end = FragmentSlice {
            fragment_id: 0,
            row_offset: 5,
            row_count: 100,
        };
        let state = dataset.serialize_partial_state(&[past_end]).unwrap();
        let error = scan_error(&dir, &state, &["id"], None).await;
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains(
                "outside fragment bounds: fragment_id=0, row_offset=5, row_count=100, physical_row_count=10"
            ),
            "{error}"
        );

        let overflowing = FragmentSlice {
            fragment_id: 0,
            row_offset: 1,
            row_count: u64::MAX,
        };
        let error = dataset.serialize_partial_state(&[overflowing]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let expected = format!(
            "end overflow: fragment_id=0, row_offset=1, row_count={}, physical_row_count=unknown",
            u64::MAX
        );
        assert!(error.to_string().contains(&expected), "{error}");
    }
}
