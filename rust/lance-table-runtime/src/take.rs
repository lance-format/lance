// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Point reads over a table snapshot using offsets, row IDs, or physical addresses.

mod offsets;
mod projection;

use std::borrow::Cow;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, RecordBatch, StructArray, UInt64Array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_schema::{ArrowError, DataType, Field, SchemaRef};
use arrow_select::concat::concat_batches;
use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture};
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::{Projection, Schema};
use lance_core::utils::address::RowAddress;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, ROW_ADDR, ROW_OFFSET, Result};
use lance_encoding::data::concat_decoded_arrays;
use lance_io::read_budget::{QueryId, ReadMemoryBudget, Reservation};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::DEFAULT_CLOUD_IO_PARALLELISM;
use lance_select::bitmap_to_ranges;
use lance_table::format::Fragment;
use lance_table::rowids::compute_row_offset_array;
use roaring::RoaringBitmap;

use crate::fragment::{BaseSchedulers, FragmentReadContext};
use crate::rowids::resolve_take_row_ids;
use crate::{FragReadConfig, FragmentReader, Table, TableView};

#[doc(hidden)]
pub use offsets::{RowOffsetLookup, row_offsets_to_row_addresses};
pub use projection::TakeProjection;

/// Select rows within the checked-out snapshot.
#[derive(Clone, Copy, Debug)]
pub enum TakeSelection<'a> {
    /// Zero-based positions among live rows in manifest order.
    Indices(&'a [u64]),
    /// Stable row IDs, or physical addresses if stable IDs are disabled.
    RowIds(&'a [u64]),
    /// Physical addresses formed from a fragment ID and physical offset.
    RowAddresses(&'a [u64]),
}

impl TakeSelection<'_> {
    fn is_empty(self) -> bool {
        match self {
            Self::Indices(rows) | Self::RowIds(rows) | Self::RowAddresses(rows) => rows.is_empty(),
        }
    }
}

/// How to handle missing stable row IDs in a point take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingRowPolicy {
    /// Drop unresolved IDs from the result.
    #[default]
    Ignore,
    /// Fail if an ID is missing or deleted.
    Error,
}

/// Options for [`Table::take_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TakeOptions {
    /// Append `_rowaddr` when it is absent from the projection. Every resolved
    /// address must then produce a row.
    pub with_row_address: bool,
    /// Permit deleted rows to be read. Use only when the IDs are known to be
    /// live. For stable IDs, overlapping fragment spans still consult deletions
    /// to distinguish current rows from superseded copies.
    pub ignore_deletions: bool,
    /// How to handle stable IDs that do not resolve to a physical address.
    pub missing_row_policy: MissingRowPolicy,
    /// Cap current-format data reads on the primary base and deletion-vector
    /// loads when converting logical row offsets to physical addresses.
    ///
    /// By default the object store chooses the limit. Additional bases, legacy
    /// data files, and other auxiliary metadata reads use their own schedulers.
    pub io_parallelism: Option<NonZeroU32>,
}

impl Table {
    /// Take live rows by zero-based position in the snapshot.
    ///
    /// Results preserve request order and duplicates. The schema controls the
    /// output names and order, including any requested system columns. An
    /// empty projection preserves the row count. Out-of-bounds positions
    /// return an error.
    ///
    /// ```
    /// # use lance_table_runtime::Table;
    /// # async fn example(table: &Table) -> lance_core::Result<()> {
    /// let projection = table.schema().project_preserve_system_columns(&["id", "_rowoffset"])?;
    /// let batch = table.take(&[3, 0, 3], &projection).await?;
    /// assert_eq!(batch.num_rows(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take(&self, indices: &[u64], projection: &Schema) -> Result<RecordBatch> {
        self.take_with_io_parallelism(indices, projection, None)
            .await
    }

    /// Take rows by stable row ID. Tables without stable IDs interpret the IDs
    /// as physical addresses. Missing stable IDs and deleted rows are omitted.
    ///
    /// ```
    /// # use lance_table_runtime::Table;
    /// # async fn example(table: &Table, row_id: u64) -> lance_core::Result<()> {
    /// let projection = table.schema().project_preserve_system_columns(&["_rowid", "id"])?;
    /// let batch = table.take_rows(&[row_id], &projection).await?;
    /// # let _ = batch;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take_rows(&self, row_ids: &[u64], projection: &Schema) -> Result<RecordBatch> {
        let projection = TakeProjection::try_new(self.manifest.clone(), projection)?;
        self.take_with_options(
            TakeSelection::RowIds(row_ids),
            &projection,
            TakeOptions::default(),
        )
        .await
    }

    /// Take live rows by position with an optional positive I/O concurrency cap.
    ///
    /// See [`TakeOptions::io_parallelism`] for the reads covered by the cap.
    ///
    /// ```
    /// # use std::num::NonZeroU32;
    /// # use lance_table_runtime::Table;
    /// # async fn example(table: &Table) -> lance_core::Result<()> {
    /// let batch = table.take_with_io_parallelism(&[4], table.schema(), NonZeroU32::new(8)).await?;
    /// # let _ = batch;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take_with_io_parallelism(
        &self,
        indices: &[u64],
        projection: &Schema,
        io_parallelism: Option<NonZeroU32>,
    ) -> Result<RecordBatch> {
        let projection = TakeProjection::try_new(self.manifest.clone(), projection)?;
        self.take_with_options(
            TakeSelection::Indices(indices),
            &projection,
            TakeOptions {
                io_parallelism,
                ..Default::default()
            },
        )
        .await
    }

    /// Take rows using a resolved schema and explicit read options.
    ///
    /// The projection must have been resolved against this snapshot's schema.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_table_runtime::{Table, TakeOptions, TakeProjection, TakeSelection};
    /// # async fn example(table: Arc<Table>, address: u64) -> lance_core::Result<()> {
    /// let projection = TakeProjection::try_new(table.clone(), table.schema())?;
    /// let batch = table
    ///     .take_with_options(
    ///         TakeSelection::RowAddresses(&[address]),
    ///         &projection,
    ///         TakeOptions::default(),
    ///     )
    ///     .await?;
    /// # let _ = batch;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take_with_options(
        &self,
        selection: TakeSelection<'_>,
        projection: &TakeProjection,
        options: TakeOptions,
    ) -> Result<RecordBatch> {
        self.take_with_options_with_io_stats(selection, projection, options, None)
            .await
    }

    /// Take rows while attributing current-format data-file I/O to `io_stats`.
    #[doc(hidden)]
    pub async fn take_with_options_with_io_stats(
        &self,
        selection: TakeSelection<'_>,
        projection: &TakeProjection,
        options: TakeOptions,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<RecordBatch> {
        self.view()
            .take_with_options_with_io_stats(selection, projection, options, io_stats)
            .await
    }

    /// Read the physical inputs for a caller's output expressions. An empty
    /// address selection returns `None` so the caller can supply its output schema.
    #[doc(hidden)]
    pub fn take_physical<'a>(
        &'a self,
        selection: TakeSelection<'a>,
        projection: &'a Projection,
        with_row_offset: bool,
        options: TakeOptions,
    ) -> BoxFuture<'a, Result<Option<RecordBatch>>> {
        self.take_physical_with_io_stats(selection, projection, with_row_offset, options, None)
    }

    /// Read physical inputs while attributing current-format data-file I/O to `io_stats`.
    #[doc(hidden)]
    pub fn take_physical_with_io_stats<'a>(
        &'a self,
        selection: TakeSelection<'a>,
        projection: &'a Projection,
        with_row_offset: bool,
        options: TakeOptions,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> BoxFuture<'a, Result<Option<RecordBatch>>> {
        self.view().take_physical_with_io_stats(
            selection,
            projection,
            with_row_offset,
            options,
            io_stats,
        )
    }
}

impl<'a> TableView<'a> {
    /// Take rows while attributing current-format data-file I/O to `io_stats`.
    #[doc(hidden)]
    pub async fn take_with_options_with_io_stats(
        &self,
        selection: TakeSelection<'_>,
        projection: &TakeProjection,
        options: TakeOptions,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<RecordBatch> {
        projection.take(*self, selection, options, io_stats).await
    }

    /// Read physical inputs while attributing current-format data-file I/O to `io_stats`.
    #[doc(hidden)]
    pub fn take_physical_with_io_stats<'b>(
        self,
        selection: TakeSelection<'b>,
        projection: &'b Projection,
        with_row_offset: bool,
        options: TakeOptions,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> BoxFuture<'b, Result<Option<RecordBatch>>>
    where
        'a: 'b,
    {
        // Keep fragment reader futures out of the layout of callers that
        // compose takes with deeply nested scan and index operations.
        async move {
            self.take_physical_impl(selection, projection, with_row_offset, options, io_stats)
                .await
        }
        .boxed()
    }

    async fn take_physical_impl(
        &self,
        selection: TakeSelection<'_>,
        projection: &Projection,
        with_row_offset: bool,
        options: TakeOptions,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<Option<RecordBatch>> {
        if selection.is_empty() {
            return Ok(None);
        }
        let store = &self.state.storage;
        let store_io_parallelism = store.io_parallelism();
        let fragment_concurrency = options
            .io_parallelism
            .map_or(store_io_parallelism, |limit| {
                store_io_parallelism.min(limit.get() as usize)
            });
        let row_addrs = match selection {
            TakeSelection::Indices(indices) => {
                let row_addrs = self
                    .row_offsets_to_row_addresses(indices, fragment_concurrency)
                    .await?;
                if let Some(position) = row_addrs
                    .iter()
                    .position(|&addr| addr == RowAddress::TOMBSTONE_ROW)
                {
                    return Err(Error::invalid_input(format!(
                        "take index {} is out of bounds for a table with {} rows",
                        indices[position],
                        self.count_rows().await?
                    )));
                }
                Cow::Owned(row_addrs)
            }
            TakeSelection::RowIds(row_ids) => self.resolve_row_ids(row_ids, options).await?,
            TakeSelection::RowAddresses(row_addrs) => Cow::Borrowed(row_addrs),
        };
        if row_addrs.is_empty() {
            return Ok(None);
        }

        // Keep an internal address so empty and constant projections retain row counts.
        let mut read_config = FragReadConfig::default()
            .with_row_id(projection.with_row_id)
            .with_row_address(projection.with_row_addr || projection.is_empty())
            .with_row_created_at_version(projection.with_row_created_at_version)
            .with_row_last_updated_at_version(projection.with_row_last_updated_at_version)
            .with_ignore_deletions(options.ignore_deletions);
        // Cap primary-base multi-fragment take concurrency when the caller did
        // not pass an explicit `io_parallelism` override: one shared
        // `ScanScheduler` bounds the I/O buffer budget, while scaling its IOP
        // slots across multiple fragments (up to 16x store parallelism, capped
        // at 1,024) preserves cloud throughput across many S3 objects without
        // spawning 64 independent schedulers (4,096 sockets).
        const MAX_AUTO_MULTI_FRAG_IO_PARALLELISM: usize = 1024;
        const MAX_AUTO_MULTI_FRAG_SCALE: usize = 16;

        let config = SchedulerConfig::max_bandwidth(store);
        let scan_scheduler = match options.io_parallelism {
            Some(io_parallelism) => {
                ScanScheduler::new_with_io_parallelism(store.clone(), config, io_parallelism)
            }
            None => {
                // Only auto-scale multi-fragment cloud IOPs when the store is
                // running at its unmodified cloud default parallelism. Any
                // user override (such as `LANCE_IO_THREADS=1/2/4` or
                // `StorageParams::io_parallelism`) or sub-default store
                // keeps `ScanScheduler::new(store, config)` so neither global
                // nor per-file concurrency can exceed the configured cap, even
                // when fragment workloads are unbalanced.
                let default_io_parallelism = store.default_io_parallelism();
                let active_fragments =
                    count_distinct_fragments(&row_addrs, MAX_AUTO_MULTI_FRAG_SCALE)
                        .min(fragment_concurrency);
                if active_fragments > 1
                    && store.is_cloud()
                    && store_io_parallelism == default_io_parallelism
                    && store_io_parallelism >= DEFAULT_CLOUD_IO_PARALLELISM
                {
                    let scaled = store_io_parallelism
                        .saturating_mul(active_fragments)
                        .min(MAX_AUTO_MULTI_FRAG_IO_PARALLELISM)
                        .max(store_io_parallelism);
                    match NonZeroU32::new(u32::try_from(scaled).unwrap_or(u32::MAX)) {
                        Some(cap) => {
                            ScanScheduler::new_with_io_parallelism(store.clone(), config, cap)
                        }
                        None => ScanScheduler::new(store.clone(), config),
                    }
                } else {
                    ScanScheduler::new(store.clone(), config)
                }
            }
        };
        // Share one primary-base scheduler and one per-base cache across every
        // fragment read in this take so concurrent fragments do not multiply
        // independent scheduler budgets or unbounded socket fan-out.
        read_config = read_config
            .with_scan_scheduler(scan_scheduler)
            .with_base_schedulers(BaseSchedulers::max_bandwidth());

        let physical_schema = projection.to_bare_schema();
        let mut batch = self
            .take_addresses(
                &row_addrs,
                &physical_schema,
                read_config,
                fragment_concurrency,
                io_stats,
            )
            .await?;

        if options.with_row_address || with_row_offset {
            if batch.num_rows() != row_addrs.len() {
                return Err(Error::not_supported_source(format!(
                    "Expected {} rows, got {}.  A take operation that includes row addresses must not target deleted rows.",
                    row_addrs.len(),
                    batch.num_rows()
                ).into()));
            }

            let row_addr_col = UInt64Array::from(row_addrs.into_owned());
            if with_row_offset && batch.column_by_name(ROW_OFFSET).is_none() {
                // Only fragments holding taken rows need their deletion vectors.
                let fragment_ids = row_addr_col
                    .values()
                    .iter()
                    .map(|&addr| RowAddress::new_from_u64(addr).fragment_id())
                    .collect::<RoaringBitmap>();
                let offsets = self.fragment_row_offsets(Some(&fragment_ids)).await?;
                let row_offset_col = compute_row_offset_array(&row_addr_col, &offsets)?;
                batch = batch.try_with_column(
                    Field::new(ROW_OFFSET, DataType::UInt64, false),
                    Arc::new(row_offset_col),
                )?;
            }
            if options.with_row_address && batch.column_by_name(ROW_ADDR).is_none() {
                batch = batch.try_with_column(
                    Field::new(ROW_ADDR, DataType::UInt64, false),
                    Arc::new(row_addr_col),
                )?;
            }
        }

        Ok(Some(batch))
    }

    async fn resolve_row_ids<'b>(
        &self,
        row_ids: &'b [u64],
        options: TakeOptions,
    ) -> Result<Cow<'b, [u64]>> {
        if !self.manifest.uses_stable_row_ids() {
            return Ok(Cow::Borrowed(row_ids));
        }
        let table = self.to_table();
        let Some(resolved) =
            resolve_take_row_ids(&table, row_ids, !options.ignore_deletions).await?
        else {
            return Ok(Cow::Borrowed(row_ids));
        };
        if options.missing_row_policy == MissingRowPolicy::Error
            && let Some(first_missing_index) = resolved.iter().position(Option::is_none)
        {
            let resolved_count = resolved.iter().filter(|address| address.is_some()).count();
            return Err(Error::invalid_input(format!(
                "Could not resolve all requested row IDs: requested {}, resolved {}; first missing row ID {} was deleted or not found",
                row_ids.len(),
                resolved_count,
                row_ids[first_missing_index]
            )));
        }
        Ok(Cow::Owned(
            resolved.into_iter().flatten().map(u64::from).collect(),
        ))
    }

    async fn take_addresses(
        &self,
        row_addrs: &[u64],
        schema: &Schema,
        config: FragReadConfig,
        concurrency: usize,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<RecordBatch> {
        let first = RowAddress::from(row_addrs[0]);
        let last = RowAddress::from(row_addrs[row_addrs.len() - 1]);
        let mut sorted = true;
        let mut contiguous = first.fragment_id() == last.fragment_id();
        for pair in row_addrs.windows(2) {
            sorted &= pair[0] <= pair[1];
            contiguous &= pair[0].checked_add(1) == Some(pair[1]);
        }
        if contiguous {
            let fragment_id = first.fragment_id();
            let metadata = self
                .load_fragment(u64::from(fragment_id))
                .await?
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "rowaddr start: {} belongs to non-existent fragment: {fragment_id}",
                        row_addrs[0]
                    ))
                })?;
            if let Some(io_stats) = io_stats.as_ref() {
                io_stats.record_fragments_selected(1);
            }
            let read_ctx = self.read_context();
            let reader = FragmentReader::open_with_io_stats(
                &read_ctx,
                metadata.as_ref(),
                schema,
                config,
                io_stats,
            )
            .await?;
            let range = first.row_offset() as u64..last.row_offset() as u64 + 1;
            let _charge = charge_read(self.state.session.read_budget(), &reader, || {
                vec![range.clone()]
            })
            .await?;
            return reader
                .read_range_as_batch(range.start as usize..range.end as usize)
                .await;
        }

        if sorted {
            return self
                .take_fragment_groups(row_addrs, schema, config, concurrency, false, io_stats)
                .await;
        }

        let mut unique = row_addrs.to_vec();
        unique.sort_unstable();
        unique.dedup();
        // The reorder below matches rows by their returned _rowaddr values, so
        // the column is force-enabled here even when the caller did not ask for
        // it; remember whether it was requested so it can be dropped afterwards.
        let row_addr_requested = config.with_row_address;
        let batch = self
            .take_fragment_groups(
                &unique,
                schema,
                config.with_row_address(true),
                concurrency,
                true,
                io_stats,
            )
            .await?;

        // Some rows may have been deleted. Reorder using returned addresses
        // and restore duplicates from the original request.
        let row_addr_index = batch
            .schema_ref()
            .fields()
            .iter()
            .position(|field| field.name() == ROW_ADDR)
            .ok_or_else(|| Error::internal("_rowaddr column not found"))?;
        let returned = batch
            .column(row_addr_index)
            .as_primitive::<UInt64Type>()
            .values();
        let positions: HashMap<u64, u64> = returned
            .iter()
            .enumerate()
            .map(|(index, &address)| (address, index as u64))
            .collect();
        let indices: UInt64Array = row_addrs
            .iter()
            .filter_map(|address| positions.get(address).copied())
            .collect();
        debug_assert!(indices.len() >= batch.num_rows());

        // Arrow's take kernel does not handle empty structs.
        let reordered = take_struct_array(&batch.into(), &indices)?;
        let mut result: RecordBatch = reordered.into();
        if !row_addr_requested {
            // Keep the output schema independent of the requested address
            // order: the sorted and contiguous paths never return _rowaddr.
            result.remove_column(row_addr_index);
        }
        Ok(result)
    }

    async fn take_fragment_groups(
        &self,
        sorted_addrs: &[u64],
        schema: &Schema,
        config: FragReadConfig,
        concurrency: usize,
        reorder: bool,
        io_stats: Option<Arc<dyn IoStatsRecorder>>,
    ) -> Result<RecordBatch> {
        if sorted_addrs.is_empty() {
            return Err(Error::internal("No fragments resolved for a nonempty take"));
        }

        // Share a single commit-free read context across every fragment read.
        let read_ctx = self.read_context();
        let read_budget = self.state.session.read_budget();
        let first_fragment_id = RowAddress::from(sorted_addrs[0]).fragment_id();
        let last_fragment_id = RowAddress::from(sorted_addrs[sorted_addrs.len() - 1]).fragment_id();
        if first_fragment_id == last_fragment_id {
            let metadata = self
                .load_fragment(u64::from(first_fragment_id))
                .await?
                .ok_or_else(|| {
                    missing_fragment_error(sorted_addrs[0], first_fragment_id, reorder)
                })?;
            if let Some(io_stats) = io_stats.as_ref() {
                io_stats.record_fragments_selected(1);
            }
            let offsets = sorted_addrs
                .iter()
                .map(|&address| RowAddress::from(address).row_offset())
                .collect();
            let (batch, _charge) = read_fragment(
                &read_ctx,
                metadata.as_ref(),
                offsets,
                schema,
                config.with_reader_priority(0),
                io_stats,
                read_budget,
            )
            .await?;
            return Ok(batch);
        }

        let mut chunks = Vec::new();
        let mut fragment_ids = Vec::new();
        for addresses in sorted_addrs.chunk_by(|a, b| {
            RowAddress::from(*a).fragment_id() == RowAddress::from(*b).fragment_id()
        }) {
            chunks.push(addresses);
            fragment_ids.push(u64::from(RowAddress::from(addresses[0]).fragment_id()));
        }
        let resolved = self.load_fragments(&fragment_ids).await?;
        drop(fragment_ids);
        if resolved.len() != chunks.len() {
            return Err(Error::internal(format!(
                "load_fragments returned {} entries for {} requested fragments",
                resolved.len(),
                chunks.len()
            )));
        }

        let fragments: Vec<&Fragment> = chunks
            .iter()
            .zip(&resolved)
            .map(|(addresses, metadata)| {
                let fragment_id = RowAddress::from(addresses[0]).fragment_id();
                metadata
                    .as_deref()
                    .ok_or_else(|| missing_fragment_error(addresses[0], fragment_id, reorder))
            })
            .collect::<Result<_>>()?;
        if let Some(io_stats) = io_stats.as_ref() {
            io_stats.record_fragments_selected(fragments.len());
        }

        let mut batches = Vec::with_capacity(fragments.len());
        let mut charges = Vec::with_capacity(if read_budget.is_some() {
            fragments.len()
        } else {
            0
        });
        // Stream by index so offsets are materialized lazily within the buffered
        // concurrency window and borrowed references stay out of stream::Map's input.
        let mut reads = futures::stream::iter(0..fragments.len())
            .map(|group_idx| {
                let offsets = chunks[group_idx]
                    .iter()
                    .map(|&address| RowAddress::from(address).row_offset())
                    .collect();
                read_fragment(
                    &read_ctx,
                    fragments[group_idx],
                    offsets,
                    schema,
                    config
                        .clone()
                        .with_reader_priority(u32::try_from(group_idx).unwrap_or(u32::MAX)),
                    io_stats.clone(),
                    read_budget,
                )
            })
            .buffered(concurrency);
        while let Some((batch, charge)) = reads.try_next().await? {
            batches.push(batch);
            if let Some(charge) = charge {
                charges.push(charge);
            }
        }
        let first = batches
            .first()
            .ok_or_else(|| Error::internal("No fragments resolved for a nonempty take"))?;
        concat_fragments(first.schema_ref(), &batches)
    }
}

/// Combines the rows read from several fragments, each with its own dictionaries.
///
/// Arrow merges dictionaries without finding every duplicate, so it can report more
/// distinct values than the key type addresses when the values do fit. They are
/// merged exactly then. Values that do not fit keep Arrow's error.
fn concat_fragments(schema: &SchemaRef, batches: &[RecordBatch]) -> Result<RecordBatch> {
    match concat_batches(schema, batches) {
        Err(ArrowError::DictionaryKeyOverflowError) => {
            let columns = (0..schema.fields().len())
                .map(|index| {
                    let arrays = batches
                        .iter()
                        .map(|batch| batch.column(index).as_ref())
                        .collect::<Vec<_>>();
                    concat_decoded_arrays(&arrays)
                })
                .collect::<Result<Vec<_>>>()
                .map_err(|_| ArrowError::DictionaryKeyOverflowError)?;
            Ok(RecordBatch::try_new(schema.clone(), columns)?)
        }
        result => Ok(result?),
    }
}

/// Count distinct fragment IDs in `row_addrs`, stopping early at `cap`.
fn count_distinct_fragments(row_addrs: &[u64], cap: usize) -> usize {
    if cap <= 1 || row_addrs.is_empty() {
        return usize::from(!row_addrs.is_empty());
    }
    let mut seen: Vec<u32> = Vec::with_capacity(cap);
    for &addr in row_addrs {
        let frag_id = RowAddress::from(addr).fragment_id();
        if !seen.contains(&frag_id) {
            seen.push(frag_id);
            if seen.len() >= cap {
                return cap;
            }
        }
    }
    seen.len()
}

/// Charges what reading `ranges` with `reader` loads to the session's read
/// memory budget, without waiting: a take's caller may hold a paused scan
/// whose memory only it can release. `ranges` is built only under a read memory limit.
async fn charge_read(
    read_budget: Option<&Arc<ReadMemoryBudget>>,
    reader: &FragmentReader,
    ranges: impl FnOnce() -> Vec<Range<u64>>,
) -> Result<Option<Reservation>> {
    let Some(read_budget) = read_budget else {
        return Ok(None);
    };
    let estimate = reader.estimate_read(ranges().into()).await?;
    Ok(Some(
        read_budget
            .reader(QueryId::unique())
            .charge(estimate.bytes + estimate.decoded_bytes),
    ))
}

fn missing_fragment_error(row_addr: u64, fragment_id: u32, reorder: bool) -> Error {
    if reorder {
        Error::invalid_input(format!(
            "Unknown fragment id {fragment_id} in fragment filter; not part of the current dataset version"
        ))
    } else {
        Error::invalid_input(format!(
            "rowaddr {row_addr} belongs to non-existent fragment: {fragment_id}"
        ))
    }
}

// Spell out the Send bound for callers buffering reads across fragments.
#[allow(clippy::manual_async_fn)]
fn read_fragment<'a>(
    read_ctx: &'a FragmentReadContext,
    fragment: &'a Fragment,
    offsets: Vec<u32>,
    schema: &'a Schema,
    config: FragReadConfig,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
    read_budget: Option<&'a Arc<ReadMemoryBudget>>,
) -> impl Future<Output = Result<(RecordBatch, Option<Reservation>)>> + Send + use<'a> {
    async move {
        let reader =
            FragmentReader::open_with_io_stats(read_ctx, fragment, schema, config, io_stats)
                .await?;
        let charge = charge_read(read_budget, &reader, || {
            bitmap_to_ranges(&offsets.iter().copied().collect())
        })
        .await?;
        Ok((reader.take_rows(&offsets).await?, charge))
    }
}

fn take_struct_array(array: &StructArray, indices: &UInt64Array) -> Result<StructArray> {
    let nulls = array.nulls().map(|nulls| {
        let is_valid = indices
            .iter()
            .map(|index| index.is_some_and(|index| nulls.is_valid(index as usize)));
        NullBuffer::new(BooleanBuffer::new(
            Buffer::from_iter(is_valid),
            0,
            indices.len(),
        ))
    });

    if array.fields().is_empty() {
        return Ok(StructArray::new_empty_fields(indices.len(), nulls));
    }

    let arrays = array
        .columns()
        .iter()
        .map(|array| {
            let array = match array.data_type() {
                DataType::Struct(_) => Arc::new(take_struct_array(array.as_struct(), indices)?),
                _ => arrow_select::take::take(array, indices, None)?,
            };
            Ok(array)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(StructArray::new(array.fields().clone(), arrays, nulls))
}

#[cfg(test)]
mod tests;
