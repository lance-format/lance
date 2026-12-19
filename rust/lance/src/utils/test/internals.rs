// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-internal items reachable from this package's integration tests.
//!
//! - `pub use` re-exports items that are `pub` but live in crate-private
//!   modules, so they are reachable only through this module.
//! - Functions forward to `pub(crate)` functions of the same name.
//! - Each `*Internals` trait forwards to `pub(crate)` methods of the same
//!   name. Rust skips inaccessible inherent methods during method resolution,
//!   so a test outside the crate that imports the trait keeps the original
//!   call syntax.
//!
//! Nothing here is part of the public API.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, LazyLock};

use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::Expr;
use futures::future::BoxFuture;
use lance_core::Result;
use lance_core::cache::LanceCache;
use lance_core::datatypes::{Projection, Schema};
use lance_datafusion::exec::LanceExecutionOptions;
use lance_file::version::ConcreteFileVersion;
use lance_index::frag_reuse::CompactFragReuseIndex;
use lance_index::vector::quantizer::Quantization;
use lance_index::vector::v3::subindex::IvfSubIndex;
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_io::read_budget::QueryId;
use lance_io::scheduler::IoStats;
use lance_select::RowAddrMask;
use lance_table::format::{BasePath, Fragment, IndexMetadata, ManifestBuildConfig};
use lance_table::io::commit::CommitConfig;
use lance_table::system_index::frag_reuse::ledger::FragReuseLedger;
use lance_table::transaction::Transaction;
use lance_table_runtime::TableView;
use lance_table_runtime::caches::GlobalMetadataCache;
use lance_table_runtime::commit::TransactionReadSource;
use lance_table_runtime::fragment::{FragReadConfig, V1FragmentReader};
use object_store::path::Path;
use rand::Rng;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::CommitBuilder;
use crate::dataset::fragment::FileFragment;
use crate::dataset::scanner::Scanner;
use crate::index::prefilter::DatasetPreFilter;
use crate::index::vector::ivf::search_memory::PartitionReservation as Reservation;
use crate::index::vector::ivf::v2::IVFIndex;
use crate::io::exec::filtered_read::FilteredReadExec;
use crate::io::exec::filtered_read::FilteredReadOptions;
use crate::session::Session;

pub use crate::dataset::write::seeds::collect_write_seeds;
pub use crate::index::append::SeedHarvester;
pub use crate::index::frag_reuse_with_stable_row_ids::is_hidden_by_frag_reuse;
pub use crate::index::loading::{
    DatasetIndexInternalExt, load_all_indices, load_all_indices_by_name,
};
pub use crate::index::provenance::prune_stale_segment_coverage;
pub use crate::index::scalar::inverted::{fts_index_fragment_bitmap, load_segments};
pub use crate::index::scalar::zonemap::{
    SEED_REUSE_REPORTS, SeedReuseReport, harvest_concurrency, stored_null_bitmap_policy,
};
pub use crate::index::scalar_logical::{open_named_scalar_index, scalar_index_fragment_bitmap};
pub use crate::index::vector::details::{vector_index_details, vector_index_details_default};
pub use crate::index::vector::ivf::search_memory::{PartitionReservation, with_partition_memory};
pub use crate::utils::temporal::timestamp_to_nanos;

/// Mirrors `index::vector::ivf::v2::SCORING_TASK_BYTES`.
pub static SCORING_TASK_BYTES: LazyLock<usize> =
    LazyLock::new(|| *crate::index::vector::ivf::v2::SCORING_TASK_BYTES);

/// Mirrors `index::vector::ivf::v2::STREAMING_SEARCH_BATCH_SIZE`.
pub static STREAMING_SEARCH_BATCH_SIZE: LazyLock<usize> =
    LazyLock::new(|| *crate::index::vector::ivf::v2::STREAMING_SEARCH_BATCH_SIZE);

pub async fn fresh_fragments(
    dataset: &Dataset,
    frag_reuse_index: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
) -> Result<RoaringBitmap> {
    crate::index::provenance::fresh_fragments(dataset, frag_reuse_index, segments).await
}

pub fn io_buffer_size(dataset: &Dataset, options: &FilteredReadOptions) -> Option<u64> {
    crate::io::exec::filtered_read::io_buffer_size(dataset, options)
}

pub fn filter_read_columns(filter: &Expr, projection: &Projection) -> Vec<String> {
    crate::io::exec::filtered_read::filter_read_columns(filter, projection)
}

pub fn query_id_for_context(context: &Arc<TaskContext>) -> QueryId {
    crate::io::exec::utils::query_id_for_context(context)
}

pub async fn decode_frag_reuse_ledger(
    dataset: &Dataset,
    entry: &IndexMetadata,
) -> Result<FragReuseLedger> {
    crate::index::frag_reuse::decode_frag_reuse_ledger(dataset, entry).await
}

pub async fn load_and_sort_new_transactions(
    dataset: &Dataset,
    source: TransactionReadSource,
) -> Result<(Dataset, Vec<(u64, Arc<Transaction>)>)> {
    crate::io::commit::load_and_sort_new_transactions(dataset, source).await
}

pub fn deep_clone_copy_parallelism(
    configured_io_parallelism: usize,
    uses_streaming_copy: bool,
    stream_copy_parallelism: Option<usize>,
) -> usize {
    crate::dataset::deep_clone_copy_parallelism(
        configured_io_parallelism,
        uses_streaming_copy,
        stream_copy_parallelism,
    )
}

pub fn parse_deep_clone_stream_concurrency(value: &str) -> Result<usize> {
    crate::dataset::parse_deep_clone_stream_concurrency(value)
}

pub fn sample_row_offsets(rng: &mut impl Rng, num_rows: usize, n: usize) -> Vec<u64> {
    crate::dataset::sample_row_offsets(rng, num_rows, n)
}

pub trait ScannerInternals {
    fn execution_options(&self) -> LanceExecutionOptions;
    #[allow(async_fn_in_trait)]
    async fn try_into_dfstream(
        &self,
        options: LanceExecutionOptions,
    ) -> Result<SendableRecordBatchStream>;
}

impl ScannerInternals for Scanner {
    fn execution_options(&self) -> LanceExecutionOptions {
        Scanner::execution_options(self)
    }

    async fn try_into_dfstream(
        &self,
        options: LanceExecutionOptions,
    ) -> Result<SendableRecordBatchStream> {
        Scanner::try_into_dfstream(self, options).await
    }
}

pub trait DatasetInternals {
    fn data_file_dir_for_base(&self, base_id: Option<u32>) -> Result<Path>;
    fn table_view(&self) -> TableView<'_>;
    fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path>;
    fn find_fragment(&self, id: u64) -> Option<&Fragment>;
    fn store_params_for_base(&self, base_path: Option<&BasePath>) -> ObjectStoreParams;
    #[allow(async_fn_in_trait)]
    async fn apply_commit(
        &mut self,
        transaction: Transaction,
        build_config: &ManifestBuildConfig,
        commit_config: &CommitConfig,
    ) -> Result<()>;
    #[allow(async_fn_in_trait)]
    async fn collect_paths(
        &self,
        target_store: &ObjectStore,
    ) -> Result<Vec<(Path, Path, Option<u32>)>>;
    fn assign_stable_row_ids_for_migration(fragments: &mut [Fragment], start: u64) -> Result<u64>;
}

impl DatasetInternals for Dataset {
    fn data_file_dir_for_base(&self, base_id: Option<u32>) -> Result<Path> {
        Dataset::data_file_dir_for_base(self, base_id)
    }

    fn table_view(&self) -> TableView<'_> {
        Dataset::table_view(self)
    }

    fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path> {
        Dataset::indice_files_dir(self, index)
    }

    fn find_fragment(&self, id: u64) -> Option<&Fragment> {
        Dataset::find_fragment(self, id)
    }

    fn store_params_for_base(&self, base_path: Option<&BasePath>) -> ObjectStoreParams {
        Dataset::store_params_for_base(self, base_path)
    }

    async fn apply_commit(
        &mut self,
        transaction: Transaction,
        build_config: &ManifestBuildConfig,
        commit_config: &CommitConfig,
    ) -> Result<()> {
        Dataset::apply_commit(self, transaction, build_config, commit_config).await
    }

    async fn collect_paths(
        &self,
        target_store: &ObjectStore,
    ) -> Result<Vec<(Path, Path, Option<u32>)>> {
        Dataset::collect_paths(self, target_store).await
    }

    fn assign_stable_row_ids_for_migration(fragments: &mut [Fragment], start: u64) -> Result<u64> {
        Dataset::assign_stable_row_ids_for_migration(fragments, start)
    }
}

pub trait SessionInternals {
    fn metadata_cache(&self) -> &GlobalMetadataCache;
}

impl SessionInternals for Session {
    fn metadata_cache(&self) -> &GlobalMetadataCache {
        Session::metadata_cache(self)
    }
}

pub trait CommitBuilderInternals {
    fn with_deep_clone_files_copied(self) -> Self;
    fn with_exact_storage_format(self, storage_format: ConcreteFileVersion) -> Self;
}

impl CommitBuilderInternals for CommitBuilder<'_> {
    fn with_deep_clone_files_copied(self) -> Self {
        CommitBuilder::with_deep_clone_files_copied(self)
    }

    fn with_exact_storage_format(self, storage_format: ConcreteFileVersion) -> Self {
        CommitBuilder::with_exact_storage_format(self, storage_format)
    }
}

pub trait FileFragmentInternals {
    #[allow(async_fn_in_trait)]
    async fn open_v1_fragment_reader(
        &self,
        projection: &Schema,
        read_config: &FragReadConfig,
    ) -> Result<V1FragmentReader>;
}

impl FileFragmentInternals for FileFragment {
    async fn open_v1_fragment_reader(
        &self,
        projection: &Schema,
        read_config: &FragReadConfig,
    ) -> Result<V1FragmentReader> {
        FileFragment::open_v1_fragment_reader(self, projection, read_config).await
    }
}

pub trait FilteredReadExecInternals: Sized {
    fn with_projection(&self, projection: Projection) -> Result<Self>;
}

impl FilteredReadExecInternals for FilteredReadExec {
    fn with_projection(&self, projection: Projection) -> Result<Self> {
        FilteredReadExec::with_projection(self, projection)
    }
}

pub trait PartitionReservationInternals {
    fn unpooled() -> Arc<Reservation>;
}

impl PartitionReservationInternals for Reservation {
    fn unpooled() -> Arc<Reservation> {
        Reservation::unpooled()
    }
}

pub trait DatasetPreFilterInternals {
    fn new_with_filter_future(
        dataset: Arc<Dataset>,
        indices: &[IndexMetadata],
        filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
        force_address_domain: bool,
    ) -> DatasetPreFilter;
}

impl DatasetPreFilterInternals for DatasetPreFilter {
    fn new_with_filter_future(
        dataset: Arc<Dataset>,
        indices: &[IndexMetadata],
        filter: Option<BoxFuture<'static, Result<Arc<RowAddrMask>>>>,
        force_address_domain: bool,
    ) -> DatasetPreFilter {
        DatasetPreFilter::new_with_filter_future(dataset, indices, filter, force_address_domain)
    }
}

/// Stands in for the crate-private remapping and open-context arguments of
/// `IVFIndex::try_new`. Tests pass `None` and `Default::default()` for them, so
/// the forwarder accepts only that: no remapping and the default context.
#[derive(Debug, Default)]
pub struct DefaultIvfOpenContext;

pub trait IvfIndexInternals: Sized {
    #[allow(async_fn_in_trait, clippy::too_many_arguments)]
    async fn try_new(
        object_store: Arc<ObjectStore>,
        index_dir: Path,
        uuid: Uuid,
        frag_reuse_index: Option<Infallible>,
        file_metadata_cache: &LanceCache,
        index_cache: LanceCache,
        file_sizes: HashMap<String, u64>,
        context: DefaultIvfOpenContext,
    ) -> Result<Self>;
    #[allow(async_fn_in_trait)]
    async fn dropped_row_positions(
        &self,
        partition_id: usize,
        storage_rows: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<Option<Vec<Option<u32>>>>;
}

impl<S: IvfSubIndex + 'static, Q: Quantization> IvfIndexInternals for IVFIndex<S, Q> {
    async fn try_new(
        object_store: Arc<ObjectStore>,
        index_dir: Path,
        uuid: Uuid,
        frag_reuse_index: Option<Infallible>,
        file_metadata_cache: &LanceCache,
        index_cache: LanceCache,
        file_sizes: HashMap<String, u64>,
        DefaultIvfOpenContext: DefaultIvfOpenContext,
    ) -> Result<Self> {
        IVFIndex::try_new(
            object_store,
            index_dir,
            uuid,
            frag_reuse_index.map(|never| match never {}),
            file_metadata_cache,
            index_cache,
            file_sizes,
            Default::default(),
        )
        .await
    }

    async fn dropped_row_positions(
        &self,
        partition_id: usize,
        storage_rows: usize,
        io_stats: Option<&IoStats>,
    ) -> Result<Option<Vec<Option<u32>>>> {
        IVFIndex::dropped_row_positions(self, partition_id, storage_rows, io_stats).await
    }
}
