// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-internal index items reachable from this package's integration
//! tests through the `test-util` feature. Nothing here is part of the public
//! API; see `rust/lance/tests/README.md`.
//!
//! `pub` items of private modules are re-exported unchanged. `pub(crate)`
//! functions are forwarded by functions of the same name and signature, and
//! `pub(crate)` methods and fields by trait methods of the same name: Rust
//! skips inaccessible inherent methods during method resolution, so a test
//! outside the crate that imports the trait keeps the original call syntax.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use lance_file::reader::FileReader;
use lance_index::registry::IndexPluginRegistry;
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use lance_index::scalar::{RowAddrTranslator, RowIdRemapper, ScalarIndexParams};
use lance_index::vector::VectorIndex;
use lance_index::{IndexParams, IndexType};
use lance_io::object_store::ObjectStore;
use lance_table::format::{IndexFile, IndexMetadata, ManifestBuildConfig};
use lance_table::io::commit::CommitConfig;
use lance_table_runtime::TableView;
use object_store::path::Path;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::optimize::remapping::RemapResult;
use crate::dataset::transaction::Transaction;
use crate::index::optimize::ZoneMapMaintenance;
use crate::index::vector::VectorIndexParams;
use crate::index::{CreateIndexBuilder, IndexSegment, LogicalIvfView, LogicalVectorIndex};
use crate::session::Session;
use crate::session::index_caches::{DSIndexCache, GlobalIndexCache};
use crate::{Dataset, Result};

pub mod append;
pub mod create;
pub mod optimize;
pub mod support;

pub use super::append::{
    IndexMergeResults, fragment_reuse_affects_segments, is_definition_only_segment,
    merge_indices_with_unindexed_frags, select_segments_to_merge,
};
pub use super::lifecycle::DerivedIndexListing;
pub use super::local_fragment_aliases::{LocalFragmentRemapper, alias_cache_namespace};
pub use super::scalar::zonemap::{SEED_REUSE_REPORTS, SeedReuseReport};
pub use super::scalar_logical::{
    LogicalScalarIndex, load_named_scalar_segments, open_named_scalar_index,
    open_scalar_index_segments, scalar_index_fragment_bitmap,
};
pub use super::statistics::IndexDescriptionImpl;
pub use super::vector::details::{
    target_partition_size_from_details, vector_index_details, vector_index_details_default,
};

pub const STAGED_COVERAGE_FILE: &str = super::provenance::STAGED_COVERAGE_FILE;
pub const VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY: &str =
    super::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY;

pub static SCALAR_INDEX_PLUGIN_REGISTRY: &LazyLock<Arc<IndexPluginRegistry>> =
    &super::scalar::SCALAR_INDEX_PLUGIN_REGISTRY;

pub fn written_minor_version(segment: &IndexMetadata) -> u32 {
    super::segment::written_minor_version(segment)
}

pub async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
) -> Result<IndexMetadata> {
    super::vector::ivf::merge_segments(dataset, segments).await
}

pub async fn remap_index(
    dataset: &Dataset,
    index_id: &Uuid,
    row_id_map: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
) -> Result<RemapResult> {
    super::remap::remap_index(dataset, index_id, row_id_map, owned_fragments).await
}

pub async fn remap_deletes_all_indexed_rows(
    dataset: &Dataset,
    indexed_fragments: &RoaringBitmap,
    row_id_map: &RowAddrTranslator,
) -> Result<bool> {
    super::remap::remap_deletes_all_indexed_rows(dataset, indexed_fragments, row_id_map).await
}

pub async fn stored_merge_parameters(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<(u64, bool)> {
    super::scalar::zonemap::stored_merge_parameters(dataset, index).await
}

pub async fn decide_segment_commit(
    dataset: &Dataset,
    index_name: &str,
    column: &str,
    segments: Vec<IndexSegment>,
) -> Result<(Transaction, bool)> {
    super::lifecycle::decide_segment_commit(dataset, index_name, column, segments).await
}

pub fn vector_index_version_for(
    dataset: &Dataset,
    index_type: IndexType,
    params: &VectorIndexParams,
) -> u32 {
    super::vector::vector_index_version_for(dataset, index_type, params)
}

pub fn pack_next_fit<T>(items: Vec<(T, u64)>, limit: Option<u64>) -> Vec<Vec<T>> {
    super::optimize::pack_next_fit(items, limit)
}

pub fn default_index_name(fields: &[&str]) -> String {
    super::create::default_index_name(fields)
}

pub fn resolved_inverted_params(params: &ScalarIndexParams) -> Result<InvertedIndexParams> {
    super::create::resolved_inverted_params(params)
}

pub fn ensure_index_uuid_allowed(
    index_type: IndexType,
    params: &dyn IndexParams,
    fragments: Option<&[u32]>,
    index_uuid: Option<&Uuid>,
) -> Result<()> {
    super::create::ensure_index_uuid_allowed(index_type, params, fragments, index_uuid)
}

pub fn validate_segment_root(uuid: Uuid, files: &[IndexFile]) -> Result<()> {
    super::scalar::inverted::validate_segment_root(uuid, files)
}

pub async fn load_all_indices(dataset: &Dataset) -> Result<Arc<Vec<IndexMetadata>>> {
    super::loading::load_all_indices(dataset).await
}

pub async fn load_all_indices_by_name(dataset: &Dataset, name: &str) -> Result<Vec<IndexMetadata>> {
    super::loading::load_all_indices_by_name(dataset, name).await
}

pub fn index_type_is_known(index: &IndexMetadata) -> bool {
    super::segment::index_type_is_known(index)
}

pub fn unsupported_index_version(index: &IndexMetadata) -> Option<u32> {
    super::segment::unsupported_index_version(index)
}

pub async fn build_index_metadata_from_segments(
    dataset: &Dataset,
    index_name: &str,
    field_id: i32,
    segments: Vec<IndexSegment>,
) -> Result<Vec<IndexMetadata>> {
    super::lifecycle::build_index_metadata_from_segments(dataset, index_name, field_id, segments)
        .await
}

/// Forwards to the thread-local minor version override that segment writers
/// consult under `test-util`.
pub mod test_minor_version {
    pub fn set(minor_version: u32) {
        crate::index::segment::test_minor_version::set(minor_version)
    }

    pub fn set_for_version(index_version: i32, minor_version: u32) {
        crate::index::segment::test_minor_version::set_for_version(index_version, minor_version)
    }
}

#[allow(async_fn_in_trait)]
pub trait DatasetIndexInternals {
    fn index_cache(&self) -> &Arc<DSIndexCache>;
    fn table_view(&self) -> TableView<'_>;
    async fn apply_commit(
        &mut self,
        transaction: Transaction,
        build_config: &ManifestBuildConfig,
        commit_config: &CommitConfig,
    ) -> Result<()>;
    async fn count_all_rows(&self) -> Result<usize>;
    async fn object_store_for_index(&self, index: &IndexMetadata) -> Result<Arc<ObjectStore>>;
    fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path>;
    async fn derived_index_listing(&self, name: Option<&str>) -> Result<DerivedIndexListing>;
    async fn open_vector_index_metadata_reader(
        &self,
        object_store: &Arc<ObjectStore>,
        index_file: &Path,
        file_sizes: &HashMap<String, u64>,
    ) -> Result<FileReader>;
}

impl DatasetIndexInternals for Dataset {
    fn index_cache(&self) -> &Arc<DSIndexCache> {
        &self.index_cache
    }

    fn table_view(&self) -> TableView<'_> {
        Self::table_view(self)
    }

    async fn apply_commit(
        &mut self,
        transaction: Transaction,
        build_config: &ManifestBuildConfig,
        commit_config: &CommitConfig,
    ) -> Result<()> {
        Self::apply_commit(self, transaction, build_config, commit_config).await
    }

    async fn count_all_rows(&self) -> Result<usize> {
        Self::count_all_rows(self).await
    }

    async fn object_store_for_index(&self, index: &IndexMetadata) -> Result<Arc<ObjectStore>> {
        Self::object_store_for_index(self, index).await
    }

    fn indice_files_dir(&self, index: &IndexMetadata) -> Result<Path> {
        Self::indice_files_dir(self, index)
    }

    async fn derived_index_listing(&self, name: Option<&str>) -> Result<DerivedIndexListing> {
        Self::derived_index_listing(self, name).await
    }

    async fn open_vector_index_metadata_reader(
        &self,
        object_store: &Arc<ObjectStore>,
        index_file: &Path,
        file_sizes: &HashMap<String, u64>,
    ) -> Result<FileReader> {
        Self::open_vector_index_metadata_reader(self, object_store, index_file, file_sizes).await
    }
}

#[allow(async_fn_in_trait)]
pub trait CreateIndexBuilderInternals {
    async fn execute(self) -> Result<IndexMetadata>;
}

impl CreateIndexBuilderInternals for CreateIndexBuilder<'_> {
    async fn execute(self) -> Result<IndexMetadata> {
        Self::execute(self).await
    }
}

pub trait LocalFragmentRemapperInternals {
    fn compose(
        index: &IndexMetadata,
        then: Option<Arc<dyn RowIdRemapper>>,
    ) -> Option<Arc<dyn RowIdRemapper>>;
}

impl LocalFragmentRemapperInternals for LocalFragmentRemapper {
    fn compose(
        index: &IndexMetadata,
        then: Option<Arc<dyn RowIdRemapper>>,
    ) -> Option<Arc<dyn RowIdRemapper>> {
        Self::compose(index, then)
    }
}

pub trait LogicalVectorIndexInternals {
    fn iter(&self) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_;
}

impl LogicalVectorIndexInternals for LogicalVectorIndex {
    fn iter(&self) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_ {
        Self::iter(self)
    }
}

pub trait LogicalIvfViewInternals {
    fn segments(
        &self,
    ) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_;
}

impl LogicalIvfViewInternals for LogicalIvfView<'_> {
    fn segments(
        &self,
    ) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_ {
        Self::segments(self)
    }
}

pub trait SessionIndexInternals {
    fn index_cache(&self) -> &GlobalIndexCache;
    fn zone_map_maintenance(&self) -> &Option<Arc<tokio::sync::Mutex<ZoneMapMaintenance>>>;
}

impl SessionIndexInternals for Session {
    fn index_cache(&self) -> &GlobalIndexCache {
        &self.index_cache
    }

    fn zone_map_maintenance(&self) -> &Option<Arc<tokio::sync::Mutex<ZoneMapMaintenance>>> {
        &self.zone_map_maintenance
    }
}
