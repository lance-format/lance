// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Vector Index for Fast Approximate Nearest Neighbor (ANN) Search
//!

use lance_core::utils::{address::RowAddress, row_addr_remap::RowAddrRemap};
use lance_index::scalar::RowAddrTranslator;
use roaring::RoaringBitmap;
use std::sync::Arc;
use std::{
    any::Any,
    collections::{HashMap, HashSet},
    fmt::Display,
};

pub(crate) mod bounded_partition_stream;
pub mod builder;
pub mod dedup;
pub(crate) mod details;
pub mod hamming;
pub(super) mod hnsw_statistics;
pub mod ivf;
pub(crate) mod merge;
mod partition_artifact;
pub mod pq;
pub mod sq;
pub mod utils;

#[cfg(test)]
mod fixture_test;

use self::{ivf::*, pq::PQIndex};
use crate::dataset::rowids::{RowAddrToRowId, live_row_addr_to_row_id_lookup};
use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_schema::{DataType, Schema};
use builder::VectorIndexBuildSummary;
use builder::pipeline::{BuildInput, BuildOptions, VectorInput, build_ivf_index};
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;
use futures::stream;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_index::frag_reuse::CompactFragReuseIndex;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::progress::{IndexBuildProgress, noop_progress};
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::{RQBuildParams, RQRotationType, validate_supported_rq_num_bits};
use lance_index::vector::flat::index::{FlatBinQuantizer, FlatIndex, FlatQuantizer};
use lance_index::vector::hnsw::HNSW;
use lance_index::vector::ivf::builder::recommended_num_partitions;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::vector::storage::{file_identity_column, identity_column_for_version};
use lance_io::storage::Path;
pub use partition_artifact::PartitionArtifactBuilder;

use lance_arrow::FixedSizeListArrayExt;
use lance_index::vector::pq::ProductQuantizer;
use lance_index::vector::quantizer::QuantizationType;
use lance_index::vector::v3::shuffler::{Shuffler, create_owned_ivf_shuffler};
use lance_index::vector::v3::subindex::SubIndexType;
use lance_index::vector::{
    VectorIndex,
    hnsw::{
        builder::HnswBuildParams,
        index::{HNSWIndex, HNSWIndexOptions},
    },
    ivf::IvfBuildParams,
    pq::PQBuildParams,
    sq::{ScalarQuantizer, builder::SQBuildParams},
};
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_METADATA_SCHEMA_KEY, IndexType, pb};
use lance_io::object_reader::LazyReader;
use lance_io::storage::Storage;
use lance_io::traits::Reader;
use lance_linalg::distance::*;
use lance_table::format::{IndexFile, IndexMetadata};
use serde::Serialize;
use tracing::instrument;
use utils::get_vector_type;
use uuid::Uuid;

use super::{IndexParams, loading::DatasetIndexInternalExt};
use crate::dataset::index::dataset_format_version;
use crate::dataset::transaction::{Operation, Transaction};
use crate::{Error, Result, dataset::Dataset};

use lance_index::pb::vector_index_stage::Stage;

pub const LANCE_VECTOR_INDEX: &str = "__lance_vector_index";

/// Restrict a row-address remap to the fragments owned by one physical segment.
///
/// A segment may still contain rows from fragments it no longer owns. Those
/// rows must be removed before its remapped output can be merged without the
/// source segment's old fragment filter.
fn remap_for_owned_fragments(
    mapping: Arc<RowAddrRemap>,
    row_addrs: impl IntoIterator<Item = u64>,
    owned_fragments: &RoaringBitmap,
) -> RowAddrRemap {
    let removed_fragments = row_addrs
        .into_iter()
        .filter_map(|row_addr| {
            let fragment_id = RowAddress::from(row_addr).fragment_id();
            (!owned_fragments.contains(fragment_id)).then_some(fragment_id)
        })
        .collect();
    RowAddrRemap::with_removed_fragments(mapping, removed_fragments)
}

async fn resolve_shared_remap(
    translator: &RowAddrTranslator,
    row_addrs: impl IntoIterator<Item = u64>,
) -> Result<Arc<RowAddrRemap>> {
    match translator {
        RowAddrTranslator::Sync(mapping) => Ok(mapping.clone()),
        _ => Ok(Arc::new(translator.resolve(row_addrs).await?.into_owned())),
    }
}

fn has_unowned_fragment_rows(
    row_addrs: impl IntoIterator<Item = u64>,
    owned_fragments: &RoaringBitmap,
) -> bool {
    row_addrs
        .into_iter()
        .any(|row_addr| !owned_fragments.contains(RowAddress::from(row_addr).fragment_id()))
}

/// Reject an auxiliary file that names its identity column for one domain
/// while the manifest declares the other.
///
/// Both are written from a single `index_version`
/// ([`identity_column_for_version`]), so a disagreement means the segment was
/// produced by something other than that path -- and the identifiers inside
/// are `u64` either way, so without this check the mismatch would be read as
/// the wrong numbering system rather than reported. It turns the exact
/// foot-gun the row-address migration is about into a loud failure.
///
/// Checked where the auxiliary file is first read, so a process that already
/// holds a reconstructable state for this segment reuses it without
/// rechecking. That is the point: the case worth catching is a bad segment
/// reaching a reader that has never opened it, and a cached state was built
/// by an open that passed this check.
pub(crate) fn check_vector_identity_domain(
    aux_schema: &lance_core::datatypes::Schema,
    index_meta: &IndexMetadata,
) -> Result<()> {
    let expected = identity_column_for_version(index_meta.index_version as u32);
    let found = file_identity_column(aux_schema);
    if found == expected {
        return Ok(());
    }
    Err(Error::index(format!(
        "vector index segment '{}' ({}) stores its identities under `{found}`, but its \
         index_version {} declares the {} domain, whose column is `{expected}`. Rebuild the \
         index with create_index(..., replace: true).",
        index_meta.name,
        index_meta.uuid,
        index_meta.index_version,
        if expected == lance_core::ROW_ADDR {
            "row-address"
        } else {
            "row-id"
        },
    )))
}

/// The one identity domain every segment in `segments` agrees on: `true` when
/// they store physical row addresses, `false` when they store row ids. An
/// empty set has nothing to contradict and answers `true`.
///
/// A vector query searches every segment of an index and merges their hits on
/// the stored identifier alone, and so does a merge that folds one segment
/// into another. Neither can combine the two domains, so a disagreement is
/// reported naming both offenders rather than silently comparing a row id
/// against a row address.
///
/// Committing a mixed set under one index name is already refused
/// (`manifest_build`'s per-name check), so reaching this with one means the
/// manifest was written by something other than that path.
pub(crate) fn vector_segments_are_address_domain<'a>(
    segments: impl IntoIterator<Item = &'a IndexMetadata>,
) -> Result<bool> {
    let mut segments = segments.into_iter();
    let Some(first) = segments.next() else {
        return Ok(true);
    };
    let first_is_row_addrs = first.results_are_row_addrs();
    let Some(other) =
        segments.find(|segment| segment.results_are_row_addrs() != first_is_row_addrs)
    else {
        return Ok(first_is_row_addrs);
    };
    let describe = |segment: &IndexMetadata| {
        format!(
            "'{}' ({}, index_version {}) stores row {}",
            segment.name,
            segment.uuid,
            segment.index_version,
            if segment.results_are_row_addrs() {
                "addresses"
            } else {
                "ids"
            },
        )
    };
    Err(Error::invalid_input(format!(
        "vector index segments disagree on the identity domain they store: segment {} \
         while segment {}. A search merges their hits on that identifier alone and cannot \
         combine the two domains. Rebuild the index with create_index(..., replace: true).",
        describe(first),
        describe(other),
    )))
}

/// The translation from `segments`' stored row addresses to the row ids every
/// caller outside the index expects, or `None` when the two coincide.
///
/// A segment built in the row-address domain identifies each vector by where
/// it physically sits, so everything it reports names addresses. Every
/// consumer -- the refine step, the take, the user's `_rowid` column, the row
/// ids `find_duplicate_pairs` and the Hamming clustering document -- is keyed
/// by row id, so results are translated here, on the few rows that actually
/// come back, rather than by keeping the whole search in the row-id domain.
///
/// Every segment of one index agrees on its domain
/// (`vector_segments_are_address_domain`), so the first one answers for all.
pub(crate) async fn vector_segments_row_addr_to_row_id(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<Option<Arc<RowAddrToRowId>>> {
    if !dataset.manifest.uses_stable_row_ids()
        || !segments
            .first()
            .is_some_and(IndexMetadata::results_are_row_addrs)
    {
        return Ok(None);
    }
    // A hit can only come from a fragment one of these segments covers. A
    // segment without a bitmap makes no claim, so every live fragment is
    // loaded instead.
    let fragment_ids = match segments
        .iter()
        .map(|segment| segment.fragment_bitmap.as_ref())
        .collect::<Option<Vec<_>>>()
    {
        Some(bitmaps) => bitmaps
            .into_iter()
            .flat_map(roaring::RoaringBitmap::iter)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>(),
        None => dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect(),
    };
    Ok(Some(Arc::new(
        live_row_addr_to_row_id_lookup(dataset, fragment_ids).await?,
    )))
}

/// Translate identifiers a vector index stores into live row ids, in input
/// order.
///
/// This is the bulk form of the translation the exec boundary applies to a
/// vector search's hits, for a caller that reads a segment's stored
/// identifiers itself -- Python's `VectorIndexReader.read_partition`, say --
/// rather than receiving already-translated ones. It therefore gives the same
/// answers a search would: an address whose row has been deleted yields
/// `None`, because no search reports a deleted row either, and so does one in
/// a fragment the dataset no longer has.
///
/// Returns the input unchanged for an index that stores row ids, so a caller
/// does not have to decide which kind it has.
///
/// Note this is deliberately *not* [`crate::dataset::rowids::row_addrs_to_row_ids`],
/// which is positional and resolves a deleted slot to the id it held -- right
/// for a remap, wrong for anything reporting rows to a user.
pub async fn vector_index_row_addrs_to_row_ids(
    dataset: &Dataset,
    index_name: &str,
    addrs: impl IntoIterator<Item = Option<u64>>,
) -> Result<Vec<Option<u64>>> {
    let addrs: Vec<Option<u64>> = addrs.into_iter().collect();
    use crate::index::DatasetIndexExt;
    let segments = dataset.load_indices_by_name(index_name).await?;
    let Some(to_row_id) = vector_segments_row_addr_to_row_id(dataset, &segments).await? else {
        return Ok(addrs);
    };
    Ok(addrs
        .into_iter()
        .map(|addr| addr.and_then(|addr| to_row_id(addr)))
        .collect())
}

/// Whether a build of `params` over `dataset` stores each vector's row address
/// rather than its row id.
///
/// A build stores addresses only when every identity reaching it is one. Three
/// kinds of input are not:
///
/// - The legacy IVF_PQ writer selected by [`IndexFileVersion::Legacy`] scans
///   `_rowid` and is not part of the row-address migration.
/// - A precomputed partition map or shuffle buffer
///   ([`IvfBuildParams::precomputed_partitions_file`],
///   [`IvfBuildParams::precomputed_shuffle_buffers`]) is produced by a separate
///   process -- today `lance.indices.compute_partitions` and `compute_pq_codes`
///   -- which keys each row by its logical row id.
/// - A precomputed partition artifact
///   ([`IvfBuildParams::precomputed_partition_artifact_uri`]) carries the
///   `_rowid` values its producer was told to encode.
///
/// Each of those keeps the whole build in the row-id domain, so that what a
/// segment stores and the `index_version` it announces always agree. Changing
/// any of those producers to emit addresses is a separate change to its own
/// contract; until then, relabelling their output would be the silent
/// corruption this returning `false` prevents.
///
/// A build also stays in the row-id domain unless the dataset opts in through
/// [`VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY`]; see
/// [`fresh_vector_build_address_domain`].
///
/// Without stable row ids a row id and a row address are the same number, so
/// no build stores anything an older reader cannot read.
pub(crate) fn vector_build_stores_row_addrs(dataset: &Dataset, params: &VectorIndexParams) -> bool {
    dataset.manifest.uses_stable_row_ids()
        && !matches!(params.version, IndexFileVersion::Legacy)
        && fresh_vector_build_address_domain(
            dataset,
            match params.stages.first() {
                Some(StageParams::Ivf(ivf)) => Some(ivf),
                _ => None,
            },
        )
}

/// Experimental, test-only dataset config key that opts new vector index
/// segments into the row-address domain.
///
/// Do not set this outside tests: it is a short-term switch, not a supported
/// option, and it will be removed without deprecation once the row-address
/// domain becomes the default. Until searching and compacting address-domain
/// vector segments is as fast as the row-id domain, a vector build on a dataset
/// with stable row ids keeps storing row ids unless this key is set to
/// `"true"`. Segments already in the row-address domain keep it whatever the
/// key says: reading, extending and remapping them does not consult it.
pub(crate) const VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY: &str =
    "lance.vector_index.row_addr_domain";

/// The identity domain a vector build that extends no existing segment
/// stores: row addresses only when the dataset opts in through
/// [`VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY`] and no precomputed input names
/// the rows by row id (see [`ivf_params_name_rows_by_row_id`]).
///
/// Every fresh-build path decides its domain here, so that the column the
/// auxiliary file writes and the `index_version` `create_index` stamps agree.
pub(crate) fn fresh_vector_build_address_domain(
    dataset: &Dataset,
    ivf_params: Option<&IvfBuildParams>,
) -> bool {
    let opted_in = dataset
        .manifest
        .config
        .get(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"));
    opted_in && !ivf_params.is_some_and(ivf_params_name_rows_by_row_id)
}

/// Whether `ivf` feeds the build identities a separate producer chose, which
/// are row ids. See [`vector_build_stores_row_addrs`].
pub(crate) fn ivf_params_name_rows_by_row_id(ivf: &IvfBuildParams) -> bool {
    ivf.precomputed_partitions_file.is_some()
        || ivf.precomputed_shuffle_buffers.is_some()
        || ivf.precomputed_partition_artifact_uri.is_some()
}

/// The `index_version` a vector segment built now with `params` is stamped
/// with.
///
/// A segment that stores row addresses announces the version shared by every
/// migrated subtype; one that stores row ids keeps the version its subtype
/// carried before the migration and stays readable by releases that predate
/// it. [`vector_build_stores_row_addrs`] decides which this build is.
pub(crate) fn vector_index_version_for(
    dataset: &Dataset,
    index_type: IndexType,
    params: &VectorIndexParams,
) -> u32 {
    if vector_build_stores_row_addrs(dataset, params) {
        index_type.version() as u32
    } else {
        index_type.row_id_domain_version() as u32
    }
}

/// A materialized snapshot of one logical vector index and all of its segments.
#[derive(Debug)]
pub struct LogicalVectorIndex {
    name: String,
    column: String,
    segments: Vec<(IndexMetadata, Arc<dyn VectorIndex>)>,
}

/// An IVF-specific inspection and maintenance view over a [`LogicalVectorIndex`].
///
/// Callers must explicitly opt into this view before accessing partition-level
/// APIs so that IVF semantics stay separated from the generic logical vector
/// index abstraction.
#[derive(Clone, Copy, Debug)]
pub struct LogicalIvfView<'a> {
    logical_index: &'a LogicalVectorIndex,
}

impl LogicalVectorIndex {
    pub(crate) fn try_new(
        name: String,
        column: String,
        segments: Vec<(IndexMetadata, Arc<dyn VectorIndex>)>,
    ) -> Result<Self> {
        if segments.is_empty() {
            return Err(Error::invalid_input(format!(
                "LogicalVectorIndex '{}' on column '{}' must contain at least one segment",
                name, column
            )));
        }
        // Checked once, here, so every view built from this snapshot -- search,
        // optimize, remap -- can take one domain for all of its segments.
        vector_segments_are_address_domain(segments.iter().map(|(metadata, _)| metadata))?;

        Ok(Self {
            name,
            column,
            segments,
        })
    }

    /// Returns the logical index name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the vector column that this logical index is built on.
    pub fn column(&self) -> &str {
        &self.column
    }

    /// Returns the number of physical segments in this logical index.
    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }

    /// Returns the committed metadata for all physical segments.
    pub fn metadatas(&self) -> impl ExactSizeIterator<Item = &IndexMetadata> + '_ {
        self.segments.iter().map(|(metadata, _)| metadata)
    }

    /// Whether this index's segments store physical row addresses rather than
    /// row ids. Every segment agrees (`LogicalVectorIndex::try_new` checks).
    pub fn results_are_row_addrs(&self) -> bool {
        self.segments[0].0.results_are_row_addrs()
    }

    /// Returns the indexed row count for each segment.
    pub fn num_rows_per_segment(&self) -> Vec<(Uuid, u64)> {
        self.segments
            .iter()
            .map(|(metadata, index)| (metadata.uuid, index.num_rows()))
            .collect()
    }

    /// Returns an IVF view over this logical index.
    ///
    /// This is currently fallible only to leave room for future non-IVF vector
    /// index families. All vector indices currently opened through this path are
    /// IVF-backed.
    pub fn as_ivf(&self) -> Result<LogicalIvfView<'_>> {
        Ok(LogicalIvfView {
            logical_index: self,
        })
    }

    pub(crate) fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_ {
        self.segments
            .iter()
            .map(|(metadata, index)| (metadata, index))
    }
}

impl<'a> LogicalIvfView<'a> {
    pub(crate) fn indices(&self) -> impl ExactSizeIterator<Item = &Arc<dyn VectorIndex>> + '_ {
        self.logical_index.iter().map(|(_, index)| index)
    }

    pub(crate) fn segments(
        &self,
    ) -> impl ExactSizeIterator<Item = (&IndexMetadata, &Arc<dyn VectorIndex>)> + '_ {
        self.logical_index.iter()
    }

    /// Returns the partition count for each segment in this IVF index.
    pub fn num_partitions_per_segment(&self) -> Vec<(Uuid, usize)> {
        self.logical_index
            .iter()
            .map(|(metadata, index)| (metadata.uuid, index.ivf_model().num_partitions()))
            .collect()
    }

    /// Returns the partition sizes for each segment in this IVF index.
    pub fn partition_sizes(&self) -> Vec<(Uuid, Vec<usize>)> {
        let mut partition_sizes = Vec::with_capacity(self.logical_index.num_segments());
        for (metadata, index) in self.logical_index.iter() {
            let num_partitions = index.ivf_model().num_partitions();
            let mut sizes = Vec::with_capacity(num_partitions);
            for partition_id in 0..num_partitions {
                sizes.push(index.partition_size(partition_id));
            }
            partition_sizes.push((metadata.uuid, sizes));
        }
        partition_sizes
    }

    /// Reads one IVF partition across all segments in this logical index.
    ///
    /// The returned stream preserves segment boundaries only implicitly through
    /// concatenation order; callers should treat it as a merged partition view.
    ///
    /// This reports what the partitions physically hold, under a column named
    /// for it: `_rowaddr` holding row addresses when
    /// [`LogicalVectorIndex::results_are_row_addrs`] is true, and `_rowid`
    /// holding row ids otherwise. A caller that needs row ids on an
    /// address-domain index must translate them, as a search does at the exec
    /// boundary; translating here would deny the other callers the physical
    /// identifiers they came for. Naming the column for its domain makes a
    /// caller that expects row ids fail on a missing `_rowid` rather than take
    /// the wrong rows.
    pub async fn read_partition(
        &self,
        partition_id: usize,
        with_vector: bool,
    ) -> Result<SendableRecordBatchStream> {
        let mut schema: Option<Arc<Schema>> = None;
        let mut partition_streams = Vec::with_capacity(self.logical_index.num_segments());
        for index in self.indices() {
            let stream = index
                .partition_reader(partition_id, with_vector, &NoOpMetricsCollector)
                .await?;
            if schema.is_none() {
                schema = Some(stream.schema());
            }
            partition_streams.push(stream);
        }

        match schema {
            Some(schema) => {
                let merged = stream::select_all(partition_streams);
                if !self.logical_index.results_are_row_addrs() {
                    return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, merged)));
                }
                // Every storage reader names the identity `_rowid`, whatever
                // the file calls it.
                let schema = Arc::new(Schema::new_with_metadata(
                    schema
                        .fields()
                        .iter()
                        .map(|field| {
                            if field.name() == lance_core::ROW_ID {
                                Arc::new(lance_core::ROW_ADDR_FIELD.as_ref().clone())
                            } else {
                                field.clone()
                            }
                        })
                        .collect::<arrow_schema::Fields>(),
                    schema.metadata().clone(),
                ));
                let renamed_schema = schema.clone();
                let renamed = merged.and_then(move |batch| {
                    futures::future::ready(
                        arrow_array::RecordBatch::try_new(
                            renamed_schema.clone(),
                            batch.columns().to_vec(),
                        )
                        .map_err(datafusion::error::DataFusionError::from),
                    )
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(schema, renamed)))
            }
            None => Ok(Box::pin(RecordBatchStreamAdapter::new(
                Arc::new(Schema::empty()),
                stream::empty(),
            ))),
        }
    }
}

/// Parameters of each index stage.
#[derive(Debug, Clone)]
pub enum StageParams {
    Ivf(IvfBuildParams),
    Hnsw(HnswBuildParams),
    PQ(PQBuildParams),
    SQ(SQBuildParams),
    RQ(RQBuildParams),
}

// The version of the index file.
// `Legacy` is used for only IVF_PQ index, and is the default value.
// The other index types are using `V3`.
#[derive(Debug, Clone, Serialize)]
pub enum IndexFileVersion {
    Legacy,
    V3,
}

impl IndexFileVersion {
    pub fn try_from(version: &str) -> Result<Self> {
        match version.to_lowercase().as_str() {
            "legacy" => Ok(Self::Legacy),
            "v3" => Ok(Self::V3),
            _ => Err(Error::index(format!(
                "Invalid index file version: {}",
                version
            ))),
        }
    }
}

/// The parameters to build vector index.
#[derive(Debug, Clone)]
pub struct VectorIndexParams {
    pub stages: Vec<StageParams>,

    /// Vector distance metrics type.
    pub metric_type: MetricType,

    /// The version of the index file.
    pub version: IndexFileVersion,

    /// Skip transpose / packing for PQ and RQ storage.
    pub skip_transpose: bool,

    /// Runtime hints: optional build preferences stored in the index manifest.
    /// Keys use reverse-DNS namespacing (e.g., "lance.ivf.max_iters").
    /// Populated by the build path and merged into VectorIndexDetails at creation time.
    pub runtime_hints: HashMap<String, String>,
}

impl VectorIndexParams {
    pub fn version(&mut self, version: IndexFileVersion) -> &mut Self {
        self.version = version;
        self
    }

    pub fn skip_transpose(&mut self, skip_transpose: bool) -> &mut Self {
        self.skip_transpose = skip_transpose;
        self
    }

    pub fn ivf_flat(num_partitions: usize, metric_type: MetricType) -> Self {
        let ivf_params = IvfBuildParams::new(num_partitions);
        let stages = vec![StageParams::Ivf(ivf_params)];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub fn with_ivf_flat_params(metric_type: MetricType, ivf: IvfBuildParams) -> Self {
        let stages = vec![StageParams::Ivf(ivf)];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    /// Create index parameters for `IVF_PQ` index.
    ///
    /// Parameters
    ///
    ///  - `num_partitions`: the number of IVF partitions.
    ///  - `num_bits`: the number of bits to present the centroids used in PQ. Can only be `8` for now.
    ///  - `num_sub_vectors`: the number of sub vectors used in PQ.
    ///  - `metric_type`: how to compute distance, i.e., `L2` or `Cosine`.
    pub fn ivf_pq(
        num_partitions: usize,
        num_bits: u8,
        num_sub_vectors: usize,
        metric_type: MetricType,
        max_iterations: usize,
    ) -> Self {
        let mut stages: Vec<StageParams> = vec![];
        stages.push(StageParams::Ivf(IvfBuildParams::new(num_partitions)));

        let pq_params = PQBuildParams {
            num_bits: num_bits as usize,
            num_sub_vectors,
            max_iters: max_iterations,
            ..Default::default()
        };
        stages.push(StageParams::PQ(pq_params));

        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub fn ivf_rq(num_partitions: usize, num_bits: u8, distance_type: DistanceType) -> Self {
        Self::ivf_rq_with_rotation(
            num_partitions,
            num_bits,
            distance_type,
            RQRotationType::default(),
        )
    }

    pub fn ivf_rq_with_rotation(
        num_partitions: usize,
        num_bits: u8,
        distance_type: DistanceType,
        rotation_type: RQRotationType,
    ) -> Self {
        let ivf = IvfBuildParams::new(num_partitions);
        let rq = RQBuildParams::with_rotation_type(num_bits, rotation_type);
        let stages = vec![StageParams::Ivf(ivf), StageParams::RQ(rq)];
        Self {
            stages,
            metric_type: distance_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    /// Create index parameters with `IVF` and `PQ` parameters, respectively.
    pub fn with_ivf_pq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        pq: PQBuildParams,
    ) -> Self {
        let stages = vec![StageParams::Ivf(ivf), StageParams::PQ(pq)];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub fn with_ivf_sq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        sq: SQBuildParams,
    ) -> Self {
        let stages = vec![StageParams::Ivf(ivf), StageParams::SQ(sq)];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub fn with_ivf_rq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        rq: RQBuildParams,
    ) -> Self {
        let stages = vec![StageParams::Ivf(ivf), StageParams::RQ(rq)];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub fn ivf_hnsw(
        distance_type: DistanceType,
        ivf: IvfBuildParams,
        hnsw: HnswBuildParams,
    ) -> Self {
        let stages = vec![StageParams::Ivf(ivf), StageParams::Hnsw(hnsw)];
        Self {
            stages,
            metric_type: distance_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    /// Create index parameters with `IVF`, `PQ` and `HNSW` parameters, respectively.
    /// This is used for `IVF_HNSW_PQ` index.
    pub fn with_ivf_hnsw_pq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        hnsw: HnswBuildParams,
        pq: PQBuildParams,
    ) -> Self {
        let stages = vec![
            StageParams::Ivf(ivf),
            StageParams::Hnsw(hnsw),
            StageParams::PQ(pq),
        ];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    /// Create index parameters with `IVF`, `HNSW` and `SQ` parameters, respectively.
    /// This is used for `IVF_HNSW_SQ` index.
    pub fn with_ivf_hnsw_sq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        hnsw: HnswBuildParams,
        sq: SQBuildParams,
    ) -> Self {
        let stages = vec![
            StageParams::Ivf(ivf),
            StageParams::Hnsw(hnsw),
            StageParams::SQ(sq),
        ];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    /// Create index parameters with `IVF`, `HNSW` and `RQ` parameters.
    pub fn with_ivf_hnsw_rq_params(
        metric_type: MetricType,
        ivf: IvfBuildParams,
        hnsw: HnswBuildParams,
        rq: RQBuildParams,
    ) -> Self {
        let stages = vec![
            StageParams::Ivf(ivf),
            StageParams::Hnsw(hnsw),
            StageParams::RQ(rq),
        ];
        Self {
            stages,
            metric_type,
            version: IndexFileVersion::V3,
            skip_transpose: false,
            runtime_hints: HashMap::new(),
        }
    }

    pub(super) fn validate_quantizer_params(&self) -> Result<()> {
        let index_type = self.index_type();
        if let Some(StageParams::Ivf(ivf)) = self.stages.first()
            && ivf.precomputed_partition_artifact_uri.is_some()
        {
            ivf.validate()?;
            if index_type != IndexType::IvfPq || !matches!(self.version, IndexFileVersion::V3) {
                return Err(Error::invalid_input(
                    "precomputed_partition_artifact_uri requires a V3 IVF_PQ index",
                ));
            }
            let Some(StageParams::PQ(pq)) = self.stages.last() else {
                return Err(Error::internal("IVF_PQ parameters are missing a PQ stage"));
            };
            if pq.codebook.is_none() {
                return Err(Error::invalid_input(
                    "precomputed_partition_artifact_uri requires the PQ codebook used to encode it",
                ));
            }
            if !matches!(pq.num_bits, 4 | 8)
                || (pq.num_bits == 4 && !pq.num_sub_vectors.is_multiple_of(2))
            {
                return Err(Error::invalid_input(format!(
                    "partition artifacts require 8-bit PQ or 4-bit PQ with an even number of sub-vectors, got num_bits={} and num_sub_vectors={}",
                    pq.num_bits, pq.num_sub_vectors
                )));
            }
        }
        match (index_type, self.stages.last()) {
            (IndexType::IvfPq | IndexType::IvfHnswPq, _) => {
                reject_hamming_metric(index_type, self.metric_type)
            }
            (IndexType::IvfRq | IndexType::IvfHnswRq, Some(StageParams::RQ(rq_params))) => {
                validate_supported_rq_num_bits(rq_params.num_bits)?;
                reject_hamming_metric(index_type, self.metric_type)
            }
            _ => Ok(()),
        }
    }

    pub fn index_type(&self) -> IndexType {
        let len = self.stages.len();
        match (len, self.stages.get(1), self.stages.last()) {
            (0, _, _) => IndexType::Vector,
            (1, _, Some(StageParams::Ivf(_))) => IndexType::IvfFlat,
            (2, _, Some(StageParams::PQ(_))) => IndexType::IvfPq,
            (2, _, Some(StageParams::SQ(_))) => IndexType::IvfSq,
            (2, _, Some(StageParams::RQ(_))) => IndexType::IvfRq,
            (2, _, Some(StageParams::Hnsw(_))) => IndexType::IvfHnswFlat,
            (3, Some(StageParams::Hnsw(_)), Some(StageParams::PQ(_))) => IndexType::IvfHnswPq,
            (3, Some(StageParams::Hnsw(_)), Some(StageParams::SQ(_))) => IndexType::IvfHnswSq,
            (3, Some(StageParams::Hnsw(_)), Some(StageParams::RQ(_))) => IndexType::IvfHnswRq,
            _ => IndexType::Vector,
        }
    }
}

fn reject_hamming_metric(index_type: impl Display, metric_type: MetricType) -> Result<()> {
    if metric_type == MetricType::Hamming {
        return Err(Error::invalid_input(format!(
            "{index_type} does not support the {metric_type} metric"
        )));
    }
    Ok(())
}

impl IndexParams for VectorIndexParams {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn index_name(&self) -> &str {
        LANCE_VECTOR_INDEX
    }
}

/// Whether `column` holds at least `minimum` vectors to train a quantizer from.
///
/// The metadata-only row total settles anything already short of the floor, so
/// the validity count runs only where its answer can change the verdict.
pub async fn has_vectors_to_train(dataset: &Dataset, column: &str, minimum: usize) -> Result<bool> {
    let total = dataset.count_rows(None).await?;
    if total < minimum && !is_multivector(dataset, column)? {
        return Ok(false);
    }
    Ok(count_trainable_vectors(dataset, column, total, minimum).await? >= minimum)
}

/// Vectors in `column` available to train from.
///
/// A multivector row holds a list, so its rows bound the vectors from neither
/// side — ten rows can carry a thousand, and an empty list carries none. Those
/// are summed from the lists themselves; everything else counts the rows that
/// hold a vector. Both callers compare the count with a threshold, so `enough`
/// stops the walk as soon as the answer is settled.
pub(crate) async fn count_trainable_vectors(
    dataset: &Dataset,
    column: &str,
    total_rows: usize,
    enough: usize,
) -> Result<usize> {
    let is_multivector = is_multivector(dataset, column)?;
    if !is_multivector
        && dataset
            .schema()
            .field(column)
            .is_some_and(|field| !field.nullable)
    {
        return Ok(total_rows);
    }
    if enough == 0 {
        return Ok(0);
    }

    // A multivector batch is sized in bytes, from rows that hold vectors: a
    // run of null rows says nothing about the size of the rows after it.
    let batch_size = if is_multivector {
        // Boxed so it adds nothing to the size of an index build's future.
        Box::pin(multivector_count_batch_rows(dataset, column, total_rows)).await?
    } else {
        1024
    };
    let mut scanner = dataset.scan();
    scanner.project(&[column])?;
    // These callers need a threshold, not a full count. Bound prefetch so a
    // small training floor does not schedule reads from the rest of the table.
    // Keep batches large enough to also scan sparse or all-null inputs efficiently.
    scanner
        .batch_size(batch_size)
        .batch_readahead(1)
        .fragment_readahead(1);
    let mut batches = scanner.try_into_stream().await?;
    let mut vectors = 0_usize;
    while let Some(batch) = batches.try_next().await? {
        let array = utils::get_column_from_batch(&batch, column)?;
        if is_multivector {
            let lists = array.as_list::<i32>();
            for row in 0..lists.len() {
                if lists.is_null(row) {
                    continue;
                }
                // Null vectors inside a non-null list cannot be trained on.
                let row_vectors = lists.value(row);
                vectors = vectors.saturating_add(row_vectors.len() - row_vectors.null_count());
            }
        } else {
            vectors = vectors.saturating_add(array.len() - array.null_count());
        }
        if vectors >= enough {
            return Ok(vectors);
        }
    }
    Ok(vectors)
}

/// Bytes of multivector rows in one batch while counting their vectors.
const COUNT_VECTORS_READ_BYTES: usize = 32 * 1024 * 1024;

/// Rows of multivector `column` that fit one `COUNT_VECTORS_READ_BYTES` batch.
async fn multivector_count_batch_rows(
    dataset: &Dataset,
    column: &str,
    total_rows: usize,
) -> Result<usize> {
    let vectors_per_row =
        utils::estimate_multivector_vectors_per_row(dataset, column, total_rows, None).await?;
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    let row_bytes = utils::multivector_row_bytes(&vector_type, vectors_per_row)?;
    Ok((COUNT_VECTORS_READ_BYTES / row_bytes).clamp(1, 1024))
}

fn is_multivector(dataset: &Dataset, column: &str) -> Result<bool> {
    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    Ok(matches!(vector_type, DataType::List(_)))
}

/// The partition count a whole-table build can train.
///
/// A partition's centroid is what search ranks to choose partitions, so one
/// built from a handful of vectors prunes nothing while still paying the
/// quantizer's precision loss. The vectors available therefore cap the count,
/// at `vectors_per_partition` each.
async fn supported_num_partitions(
    dataset: &Dataset,
    column: &str,
    stages: &[StageParams],
    requested: usize,
    mode: &str,
) -> Result<usize> {
    let total = dataset.count_rows(None).await?;
    let enough = vectors_for_partitions(stages, requested);
    let vectors = count_trainable_vectors(dataset, column, total, enough).await?;
    if vectors >= enough {
        return Ok(requested);
    }

    let supported = match vectors_per_partition(stages) {
        Some(target) => requested.min(recommended_num_partitions(vectors, target)),
        None => requested.min(vectors).max(1),
    };
    if supported < requested {
        log::warn!(
            "{mode}: training {supported} of the {requested} requested IVF partitions; \
             column '{column}' holds {vectors} vectors"
        );
    }
    Ok(supported)
}

/// Vectors needed before `partitions` can each train a quantizer of their own.
///
/// The upper edge of the reduced-partition band: below this a build trains
/// fewer partitions than asked for.
fn vectors_for_partitions(stages: &[StageParams], partitions: usize) -> usize {
    partitions.saturating_mul(vectors_per_partition(stages).unwrap_or(1))
}

/// The vectors one partition's centroid should be fitted on, or `None` when the
/// index stores vectors uncompressed.
///
/// A codebook's precision loss is paid on every vector, so a centroid fitted on
/// a handful prunes nothing and still costs it. Without a codebook there is no
/// precision to lose, and KMeans needing a vector per centroid is the only
/// limit.
fn vectors_per_partition(stages: &[StageParams]) -> Option<usize> {
    vector_quantizer_minimum_rows(stages)?;
    // IVF training fits each centroid on `sample_rate` vectors, which is also
    // where KMeans starts warning (`k * 256` at the default rate). That number
    // belongs to the IVF stage: an 8-bit codebook holds the same 256 entries by
    // coincidence, and a 4-bit one asking only 16 vectors per partition would
    // train centroids that prune nothing.
    Some(
        stages
            .iter()
            .find_map(|stage| match stage {
                StageParams::Ivf(ivf) => Some(ivf.sample_rate),
                _ => None,
            })
            .unwrap_or_else(|| IvfBuildParams::default().sample_rate)
            .max(1),
    )
}

/// Rows a PQ codebook needs before it can be trained.
///
/// One row per code, which is `2^num_bits` — 256 at the default 8 bits, and not
/// 256 at any other setting. `None` when the width does not fit a `usize`.
pub fn pq_quantizer_minimum_rows(num_bits: usize) -> Option<usize> {
    1_usize.checked_shl(num_bits as u32)
}

/// Rows a vector index's quantizer needs before it can be trained.
///
/// `None` for an index type whose stages name no quantizer with a row floor.
pub(crate) fn vector_quantizer_minimum_rows(stages: &[StageParams]) -> Option<usize> {
    stages.iter().find_map(|stage| match stage {
        // A supplied codebook is what training would have produced, so the
        // build needs no vectors to fit one.
        StageParams::PQ(pq) if pq.codebook.is_none() => pq_quantizer_minimum_rows(pq.num_bits),
        _ => None,
    })
}

/// Vectors a whole-table build needs before it can train: the quantizer's
/// floor, else one if a stage learns from vectors (IVF centroids not
/// supplied, SQ bounds), else none.
pub(crate) fn vector_training_minimum_rows(stages: &[StageParams]) -> usize {
    let learns = stages.iter().any(|stage| match stage {
        StageParams::Ivf(ivf) => ivf.centroids.is_none(),
        StageParams::SQ(sq) => sq.model.is_none(),
        _ => false,
    });
    vector_quantizer_minimum_rows(stages).unwrap_or(usize::from(learns))
}

/// Prepare the shared build inputs used by both direct local builds and
/// staged shard builds.
///
/// These paths emit different file layouts, but they follow the same rules for
/// validating the vector column, deriving the effective index type, sizing IVF
/// partitions, and constructing the shuffler.
///
/// The returned shuffler owns the scratch directory it shuffles into, so callers
/// do not have to keep a guard alive for the build.
fn validate_vector_index_build_params<'a>(
    dataset: &Dataset,
    column: &str,
    params: &'a VectorIndexParams,
    mode: &str,
    untrained: bool,
) -> Result<(DataType, IndexType, &'a IvfBuildParams)> {
    let stages = &params.stages;

    if stages.is_empty() {
        return Err(Error::index(format!("{mode}: must have at least 1 stage")));
    }

    let StageParams::Ivf(ivf_params0) = &stages[0] else {
        return Err(Error::index(format!(
            "{mode}: invalid stages: {:?}",
            stages
        )));
    };

    let index_type = params.index_type();
    if index_type == IndexType::Vector {
        return Err(Error::index(format!(
            "{mode}: invalid stages: {:?}",
            stages
        )));
    }

    ivf_params0.validate()?;
    if untrained {
        // Untrained definitions drop supplied centroids and reconstruct IVF from stored hints.
        ivf_params0.validate_training_params()?;
    }

    let (vector_type, element_type) = get_vector_type(dataset.schema(), column)?;
    utils::validate_vector_index(index_type, params.metric_type, &vector_type)?;
    params.validate_quantizer_params()?;

    // Checked against the index metric: supplied IVF centroids skip IVF
    // training, and PQ trains with L2 whatever the metric.
    for stage in stages {
        match stage {
            StageParams::Ivf(ivf) => ivf
                .kmeans_algorithm
                .validate_metric(params.metric_type, "IVF")?,
            StageParams::Hnsw(hnsw) => hnsw.validate()?,
            StageParams::PQ(pq) => {
                pq.kmeans_algorithm
                    .validate_metric(params.metric_type, "PQ")?;
                let dim = utils::get_vector_dim(dataset.schema(), column)?;
                pq.validate_for_index(dim)?;
                if untrained {
                    // Untrained definitions drop supplied codebooks and reconstruct PQ with Lloyd.
                    pq.validate_training_params()?;
                    pq.validate_kmeans_params()?;
                }
            }
            StageParams::SQ(sq) => {
                if untrained {
                    sq.validate_for_untrained()?;
                } else {
                    sq.validate()?;
                }
            }
            StageParams::RQ(rq) => {
                let dim = utils::get_vector_dim(dataset.schema(), column)?;
                rq.validate_for_index(dim)?;
            }
        }
    }

    if let (Some(num_partitions), Some(centroids)) =
        (ivf_params0.num_partitions, ivf_params0.centroids.as_ref())
        && num_partitions != centroids.len()
    {
        return Err(Error::index(format!(
            "{mode}: num_partitions {} does not match precomputed IVF centroids length {}",
            num_partitions,
            centroids.len()
        )));
    }

    Ok((element_type, index_type, ivf_params0))
}

async fn prepare_vector_segment_build(
    dataset: &Dataset,
    column: &str,
    params: &VectorIndexParams,
    progress: Arc<dyn IndexBuildProgress>,
    mode: &str,
    require_precomputed_ivf: bool,
    fragment_ids: Option<&[u32]>,
) -> Result<(DataType, IndexType, IvfBuildParams, Box<dyn Shuffler>)> {
    let (element_type, index_type, ivf_params0) =
        validate_vector_index_build_params(dataset, column, params, mode, false)?;
    let stages = &params.stages;

    if require_precomputed_ivf && ivf_params0.centroids.is_none() {
        return Err(Error::index(format!(
            "{mode}: missing precomputed IVF centroids; please provide \
                 IvfBuildParams.centroids for distributed segment build"
        )));
    }

    if ivf_params0.precomputed_partition_artifact_uri.is_some()
        && (require_precomputed_ivf || fragment_ids.is_some())
    {
        return Err(Error::invalid_input(
            "precomputed_partition_artifact_uri requires a whole-dataset build",
        ));
    }

    let num_partitions = match (ivf_params0.num_partitions, ivf_params0.centroids.as_ref()) {
        (Some(num_partitions), Some(_)) => num_partitions,
        // A partition's centroid is what search ranks to choose partitions, so
        // one built from a handful of vectors prunes nothing and still costs
        // the quantizer's precision. So the vectors available cap how many
        // partitions a whole-table build trains, at the IVF sample rate each.
        //
        // A fragment subset keeps the count it was given: the segments of one
        // logical index have to agree on it.
        (Some(requested), None) if fragment_ids.is_none() => {
            supported_num_partitions(dataset, column, stages, requested, mode).await?
        }
        (Some(num_partitions), None) => num_partitions,
        (None, Some(centroids)) => centroids.len(),
        (None, None) => {
            let target_partition_size = ivf_params0
                .target_partition_size
                .unwrap_or_else(|| index_type.target_partition_size());
            if target_partition_size == 0 {
                return Err(Error::invalid_input(
                    "target_partition_size must be greater than zero",
                ));
            }
            let num_rows = match fragment_ids {
                Some(fragment_ids) => dataset.count_rows_in_fragments(fragment_ids).await?,
                None => dataset.count_rows(None).await?,
            };
            // Partitions hold vectors, so a multivector row counts once per vector.
            let num_vectors = if is_multivector(dataset, column)? {
                let per_row = utils::estimate_multivector_vectors_per_row(
                    dataset,
                    column,
                    num_rows,
                    fragment_ids,
                )
                .await?;
                num_rows.saturating_mul(per_row)
            } else {
                num_rows
            };
            recommended_num_partitions(num_vectors, target_partition_size)
        }
    };
    let mut ivf_params = ivf_params0.clone();
    ivf_params.num_partitions = Some(num_partitions);

    let format_version = dataset_format_version(dataset);
    let shuffler = create_owned_ivf_shuffler(num_partitions, format_version, Some(progress))?;

    Ok((element_type, index_type, ivf_params, shuffler))
}

/// Build a Distributed Vector Index for specific fragments
#[allow(clippy::too_many_arguments)]
#[instrument(level = "debug", skip(dataset))]
pub(crate) async fn build_distributed_vector_index(
    dataset: &Dataset,
    column: &str,
    _name: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    fragment_ids: &[u32],
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<(Uuid, Vec<IndexFile>)> {
    lance_index::resources::admission::check_unscoped_index_build("distributed vector build")?;
    let (element_type, index_type, ivf_params, shuffler) = prepare_vector_segment_build(
        dataset,
        column,
        params,
        progress.clone(),
        "Build Distributed Vector Index",
        true,
        Some(fragment_ids),
    )
    .await?;
    let stages = &params.stages;

    let ivf_centroids = ivf_params
        .centroids
        .as_ref()
        .expect("precomputed IVF centroids required for distributed indexing; checked above")
        .as_ref()
        .clone();

    let filtered_dataset = dataset.clone();

    let segment_uuid = uuid;
    let index_dir = dataset.indices_dir().join(segment_uuid.to_string());

    let fragment_filter = fragment_ids.to_vec();

    let make_ivf_model = || IvfModel::new(ivf_centroids.clone(), None);

    let make_global_pq = |pq_params: &PQBuildParams| -> Result<ProductQuantizer> {
        if pq_params.codebook.is_none() {
            return Err(Error::index(
                "Build Distributed Vector Index: missing precomputed PQ codebook; \
            please provide PQBuildParams.codebook for distributed indexing"
                    .to_string(),
            ));
        }

        let dim = crate::index::vector::utils::get_vector_dim(filtered_dataset.schema(), column)?;

        let pre_codebook = pq_params
            .codebook
            .clone()
            .expect("checked above that PQ codebook is present");
        lance_index::vector::pq::validate_supplied_codebook(
            pre_codebook.len(),
            dim,
            pq_params.num_sub_vectors,
            pq_params.num_bits,
        )?;
        let (_, value_type) =
            crate::index::vector::utils::get_vector_type(filtered_dataset.schema(), column)?;
        lance_index::vector::pq::validate_codebook_value_type(
            pre_codebook.data_type(),
            &value_type,
        )?;
        let codebook_fsl =
            arrow_array::FixedSizeListArray::try_new_from_values(pre_codebook, dim as i32)?;

        // Codes go to the nearest codeword by L2 for every metric, as in the
        // single-node build; search takes the metric from the index metadata.
        Ok(ProductQuantizer::new(
            pq_params.num_sub_vectors,
            pq_params.num_bits as u32,
            dim,
            codebook_fsl,
            MetricType::L2,
        ))
    };

    match index_type {
        IndexType::IvfFlat => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                let ivf_model = make_ivf_model();

                let summary = build_ivf_index(
                    &BuildOptions::<FlatIndex, FlatQuantizer> {
                        fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                        progress: progress.clone(),
                        ..BuildOptions::new(
                            filtered_dataset,
                            column.to_owned(),
                            index_dir.clone(),
                            params.metric_type,
                            Some(shuffler),
                            Some(ivf_params),
                            Some(()),
                            (),
                            frag_reuse_index,
                        )
                    },
                    &mut BuildInput {
                        update: None,
                        ivf: Some(ivf_model),
                        quantizer: None,
                        vectors: VectorInput::Dataset,
                    },
                    Vec::new(),
                )
                .await?;
                return Ok((segment_uuid, summary.files));
            }
            DataType::UInt8 => {
                let ivf_model = make_ivf_model();

                let summary = build_ivf_index(
                    &BuildOptions::<FlatIndex, FlatBinQuantizer> {
                        fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                        progress: progress.clone(),
                        ..BuildOptions::new(
                            filtered_dataset,
                            column.to_owned(),
                            index_dir.clone(),
                            params.metric_type,
                            Some(shuffler),
                            Some(ivf_params),
                            Some(()),
                            (),
                            frag_reuse_index,
                        )
                    },
                    &mut BuildInput {
                        update: None,
                        ivf: Some(ivf_model),
                        quantizer: None,
                        vectors: VectorInput::Dataset,
                    },
                    Vec::new(),
                )
                .await?;
                return Ok((segment_uuid, summary.files));
            }
            _ => {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid data type: {:?}",
                    element_type
                )));
            }
        },

        IndexType::IvfPq => {
            let len = stages.len();
            let StageParams::PQ(pq_params) = &stages[len - 1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            match params.version {
                IndexFileVersion::Legacy => {
                    return Err(Error::index(
                        "Distributed indexing does not support legacy IVF_PQ format".to_string(),
                    ));
                }
                IndexFileVersion::V3 => {
                    let ivf_model = make_ivf_model();
                    let global_pq = make_global_pq(pq_params)?;

                    let summary = build_ivf_index(
                        &BuildOptions::<FlatIndex, ProductQuantizer> {
                            transpose_codes: false,
                            fragment_filter: Some(Dataset::normalize_fragment_ids(
                                &fragment_filter,
                            )),
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                filtered_dataset,
                                column.to_owned(),
                                index_dir.clone(),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(pq_params.clone()),
                                (),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(global_pq),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok((segment_uuid, summary.files));
                }
            }
        }

        IndexType::IvfSq => {
            let StageParams::SQ(sq_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, ScalarQuantizer> {
                    fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        filtered_dataset,
                        column.to_owned(),
                        index_dir.clone(),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(sq_params.clone()),
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok((segment_uuid, summary.files));
        }

        IndexType::IvfHnswFlat => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            match element_type {
                DataType::UInt8 => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatBinQuantizer> {
                            fragment_filter: Some(Dataset::normalize_fragment_ids(
                                &fragment_filter,
                            )),
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                filtered_dataset,
                                column.to_owned(),
                                index_dir.clone(),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(()),
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: None,
                            quantizer: None,
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok((segment_uuid, summary.files));
                }
                _ => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatQuantizer> {
                            fragment_filter: Some(Dataset::normalize_fragment_ids(
                                &fragment_filter,
                            )),
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                filtered_dataset,
                                column.to_owned(),
                                index_dir.clone(),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(()),
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: None,
                            quantizer: None,
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok((segment_uuid, summary.files));
                }
            }
        }

        IndexType::IvfHnswPq => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let StageParams::PQ(pq_params) = &stages[2] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            let ivf_model = make_ivf_model();
            let global_pq = make_global_pq(pq_params)?;

            let summary = build_ivf_index(
                &BuildOptions::<HNSW, ProductQuantizer> {
                    transpose_codes: false,
                    fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        filtered_dataset,
                        column.to_owned(),
                        index_dir.clone(),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(pq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(global_pq),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok((segment_uuid, summary.files));
        }

        IndexType::IvfHnswSq => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let StageParams::SQ(sq_params) = &stages[2] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let summary = build_ivf_index(
                &BuildOptions::<HNSW, ScalarQuantizer> {
                    fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        filtered_dataset,
                        column.to_owned(),
                        index_dir.clone(),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(sq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok((segment_uuid, summary.files));
        }

        IndexType::IvfHnswRq => {
            let [
                _,
                StageParams::Hnsw(hnsw_params),
                StageParams::RQ(rq_params),
            ] = stages.as_slice()
            else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {stages:?}"
                )));
            };
            let ivf_model = make_ivf_model();
            let summary = build_ivf_index(
                &BuildOptions::<HNSW, RabitQuantizer> {
                    transpose_codes: false,
                    fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        filtered_dataset,
                        column.to_owned(),
                        index_dir.clone(),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(rq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: None,
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok((segment_uuid, summary.files));
        }

        IndexType::IvfRq => {
            let StageParams::RQ(rq_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Distributed Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            let ivf_model = make_ivf_model();

            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, RabitQuantizer> {
                    transpose_codes: false,
                    fragment_filter: Some(Dataset::normalize_fragment_ids(&fragment_filter)),
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        filtered_dataset,
                        column.to_owned(),
                        index_dir.clone(),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(rq_params.clone()),
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: None,
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok((segment_uuid, summary.files));
        }

        _ => {
            return Err(Error::index(format!(
                "Build Distributed Vector Index: invalid index type: {:?}",
                index_type
            )));
        }
    }
}

/// The files of a built vector index segment, and the vectors per partition
/// its IVF model was built for. That size goes into the index details, where
/// optimize reads it back to decide splits and joins.
pub(crate) struct BuiltVectorSegment {
    pub(crate) files: Vec<IndexFile>,
    /// `None` when the build was neither given a target nor derived one (a
    /// fragment subset, a multivector column, or a build that shuffled no
    /// vectors), so optimize falls back to the index type's default.
    pub(crate) target_partition_size: Option<usize>,
}

/// Build a Vector Index
#[instrument(level = "debug", skip(dataset))]
pub(crate) async fn build_vector_index(
    dataset: &Dataset,
    column: &str,
    name: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<BuiltVectorSegment> {
    build_vector_index_impl(
        dataset,
        column,
        name,
        uuid,
        params,
        frag_reuse_index,
        progress,
        None,
        false,
    )
    .await
}

/// Train a vector index's IVF model and quantizer from the whole table, or
/// from `fragment_ids` alone, and write a segment that carries that model and
/// no rows.
///
/// A distributed rebuild hands this segment to every build task as the model
/// to encode against; the segment itself is never committed.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_vector_model_segment(
    dataset: &Dataset,
    column: &str,
    name: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    fragment_ids: Option<&[u32]>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<BuiltVectorSegment> {
    build_vector_index_impl(
        dataset,
        column,
        name,
        uuid,
        params,
        frag_reuse_index,
        progress,
        fragment_ids,
        true,
    )
    .await
}

/// Build a standalone vector index segment over a subset of fragments.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_filtered_vector_index(
    dataset: &Dataset,
    column: &str,
    name: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    fragment_ids: &[u32],
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<BuiltVectorSegment> {
    build_vector_index_impl(
        dataset,
        column,
        name,
        uuid,
        params,
        frag_reuse_index,
        progress,
        Some(fragment_ids),
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn build_vector_index_impl(
    dataset: &Dataset,
    column: &str,
    name: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    progress: Arc<dyn IndexBuildProgress>,
    fragment_ids: Option<&[u32]>,
    train_only: bool,
) -> Result<BuiltVectorSegment> {
    let (element_type, index_type, ivf_params, shuffler) = prepare_vector_segment_build(
        dataset,
        column,
        params,
        progress.clone(),
        "Build Vector Index",
        false,
        fragment_ids,
    )
    .await?;
    let stages = &params.stages;

    if train_only && ivf_params.precomputed_partition_artifact_uri.is_some() {
        return Err(Error::invalid_input(
            "precomputed_partition_artifact_uri cannot be used for a model-only build",
        ));
    }
    let explicit_target = ivf_params.target_partition_size;
    let merge_write_pipeline_depth = ivf_params.merge_write_pipeline_depth;
    let num_partitions = ivf_params.num_partitions.unwrap_or(0);
    let summary = match index_type {
        IndexType::IvfFlat => match element_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                let summary = build_ivf_index(
                    &BuildOptions::<FlatIndex, FlatQuantizer> {
                        fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                        progress: progress.clone(),
                        merge_write_pipeline_depth,
                        ..BuildOptions::new(
                            dataset.clone(),
                            column.to_owned(),
                            dataset.indices_dir().clone().join(uuid.to_string()),
                            params.metric_type,
                            Some(shuffler),
                            Some(ivf_params),
                            Some(()),
                            (),
                            frag_reuse_index,
                        )
                    },
                    &mut BuildInput {
                        update: None,
                        ivf: None,
                        quantizer: None,
                        vectors: if train_only {
                            VectorInput::Prepared(Arc::new(
                                lance_index::vector::v3::shuffler::EmptyReader,
                            ))
                        } else {
                            VectorInput::Dataset
                        },
                    },
                    Vec::new(),
                )
                .await?;
                Ok(summary)
            }
            DataType::UInt8 => {
                let summary = build_ivf_index(
                    &BuildOptions::<FlatIndex, FlatBinQuantizer> {
                        fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                        progress: progress.clone(),
                        merge_write_pipeline_depth,
                        ..BuildOptions::new(
                            dataset.clone(),
                            column.to_owned(),
                            dataset.indices_dir().clone().join(uuid.to_string()),
                            params.metric_type,
                            Some(shuffler),
                            Some(ivf_params),
                            Some(()),
                            (),
                            frag_reuse_index,
                        )
                    },
                    &mut BuildInput {
                        update: None,
                        ivf: None,
                        quantizer: None,
                        vectors: if train_only {
                            VectorInput::Prepared(Arc::new(
                                lance_index::vector::v3::shuffler::EmptyReader,
                            ))
                        } else {
                            VectorInput::Dataset
                        },
                    },
                    Vec::new(),
                )
                .await?;
                Ok(summary)
            }
            _ => Err(Error::index(format!(
                "Build Vector Index: invalid data type: {:?}",
                element_type
            ))),
        },
        IndexType::IvfPq => {
            let len = stages.len();
            let StageParams::PQ(pq_params) = &stages[len - 1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            match params.version {
                IndexFileVersion::Legacy => {
                    if fragment_ids.is_some() {
                        return Err(Error::index(
                            "Build Vector Index: filtered IVF_PQ builds do not support legacy format"
                                .to_string(),
                        ));
                    }
                    if train_only {
                        return Err(Error::index(
                            "Build Vector Index: model-only IVF_PQ builds do not support legacy format"
                                .to_string(),
                        ));
                    }
                    let files = build_ivf_pq_index(
                        dataset,
                        column,
                        name,
                        uuid,
                        params.metric_type,
                        &ivf_params,
                        pq_params,
                        progress.clone(),
                    )
                    .await?;
                    // The v1 format never splits or joins its partitions, so
                    // it needs no target.
                    Ok(VectorIndexBuildSummary {
                        indices_merged: 0,
                        files,
                        num_vectors_shuffled: 0,
                    })
                }
                IndexFileVersion::V3 => {
                    let summary = build_ivf_index(
                        &BuildOptions::<FlatIndex, ProductQuantizer> {
                            transpose_codes: !params.skip_transpose,
                            fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                            progress: progress.clone(),
                            merge_write_pipeline_depth,
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                dataset.indices_dir().join(uuid.to_string()),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(pq_params.clone()),
                                (),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: None,
                            quantizer: None,
                            vectors: if train_only {
                                VectorInput::Prepared(Arc::new(
                                    lance_index::vector::v3::shuffler::EmptyReader,
                                ))
                            } else {
                                VectorInput::Dataset
                            },
                        },
                        Vec::new(),
                    )
                    .await?;
                    Ok(summary)
                }
            }
        }
        IndexType::IvfSq => {
            let StageParams::SQ(sq_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, ScalarQuantizer> {
                    fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                    progress: progress.clone(),
                    merge_write_pipeline_depth,
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        dataset.indices_dir().clone().join(uuid.to_string()),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(sq_params.clone()),
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: if train_only {
                        VectorInput::Prepared(Arc::new(
                            lance_index::vector::v3::shuffler::EmptyReader,
                        ))
                    } else {
                        VectorInput::Dataset
                    },
                },
                Vec::new(),
            )
            .await?;
            Ok(summary)
        }
        IndexType::IvfRq => {
            let StageParams::RQ(rq_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };

            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, RabitQuantizer> {
                    transpose_codes: !params.skip_transpose,
                    fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                    progress: progress.clone(),
                    merge_write_pipeline_depth,
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        dataset.indices_dir().join(uuid.to_string()),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(rq_params.clone()),
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: if train_only {
                        VectorInput::Prepared(Arc::new(
                            lance_index::vector::v3::shuffler::EmptyReader,
                        ))
                    } else {
                        VectorInput::Dataset
                    },
                },
                Vec::new(),
            )
            .await?;
            Ok(summary)
        }
        IndexType::IvfHnswFlat => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            match element_type {
                DataType::UInt8 => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatBinQuantizer> {
                            fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                            progress: progress.clone(),
                            merge_write_pipeline_depth,
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                dataset.indices_dir().clone().join(uuid.to_string()),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(()),
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: None,
                            quantizer: None,
                            vectors: if train_only {
                                VectorInput::Prepared(Arc::new(
                                    lance_index::vector::v3::shuffler::EmptyReader,
                                ))
                            } else {
                                VectorInput::Dataset
                            },
                        },
                        Vec::new(),
                    )
                    .await?;
                    Ok(summary)
                }
                _ => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatQuantizer> {
                            fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                            progress: progress.clone(),
                            merge_write_pipeline_depth,
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                dataset.indices_dir().clone().join(uuid.to_string()),
                                params.metric_type,
                                Some(shuffler),
                                Some(ivf_params),
                                Some(()),
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: None,
                            quantizer: None,
                            vectors: if train_only {
                                VectorInput::Prepared(Arc::new(
                                    lance_index::vector::v3::shuffler::EmptyReader,
                                ))
                            } else {
                                VectorInput::Dataset
                            },
                        },
                        Vec::new(),
                    )
                    .await?;
                    Ok(summary)
                }
            }
        }
        IndexType::IvfHnswPq => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let StageParams::PQ(pq_params) = &stages[2] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let summary = build_ivf_index(
                &BuildOptions::<HNSW, ProductQuantizer> {
                    fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                    progress: progress.clone(),
                    merge_write_pipeline_depth,
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        dataset.indices_dir().clone().join(uuid.to_string()),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(pq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: if train_only {
                        VectorInput::Prepared(Arc::new(
                            lance_index::vector::v3::shuffler::EmptyReader,
                        ))
                    } else {
                        VectorInput::Dataset
                    },
                },
                Vec::new(),
            )
            .await?;
            Ok(summary)
        }
        IndexType::IvfHnswSq => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let StageParams::SQ(sq_params) = &stages[2] else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {:?}",
                    stages
                )));
            };
            let summary = build_ivf_index(
                &BuildOptions::<HNSW, ScalarQuantizer> {
                    fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                    progress: progress.clone(),
                    merge_write_pipeline_depth,
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        dataset.indices_dir().clone().join(uuid.to_string()),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(sq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: if train_only {
                        VectorInput::Prepared(Arc::new(
                            lance_index::vector::v3::shuffler::EmptyReader,
                        ))
                    } else {
                        VectorInput::Dataset
                    },
                },
                Vec::new(),
            )
            .await?;
            Ok(summary)
        }
        IndexType::IvfHnswRq => {
            let [
                _,
                StageParams::Hnsw(hnsw_params),
                StageParams::RQ(rq_params),
            ] = stages.as_slice()
            else {
                return Err(Error::index(format!(
                    "Build Vector Index: invalid stages: {stages:?}"
                )));
            };
            let summary = build_ivf_index(
                &BuildOptions::<HNSW, RabitQuantizer> {
                    fragment_filter: fragment_ids.map(Dataset::normalize_fragment_ids),
                    progress: progress.clone(),
                    merge_write_pipeline_depth,
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        dataset.indices_dir().clone().join(uuid.to_string()),
                        params.metric_type,
                        Some(shuffler),
                        Some(ivf_params),
                        Some(rq_params.clone()),
                        hnsw_params.clone(),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: None,
                    quantizer: None,
                    vectors: if train_only {
                        VectorInput::Prepared(Arc::new(
                            lance_index::vector::v3::shuffler::EmptyReader,
                        ))
                    } else {
                        VectorInput::Dataset
                    },
                },
                Vec::new(),
            )
            .await?;
            Ok(summary)
        }
        _ => Err(Error::index(format!(
            "Build Vector Index: invalid index type: {:?}",
            index_type
        ))),
    }?;
    // An index built from a partition count or centroids has no target
    // partition size, so optimize would split and join it against the index
    // type's default and merge every partition built smaller than a quarter of
    // that. Record the vectors per partition the build indexed instead, counted
    // by its shuffle rather than taken from the table's rows, which include
    // null vectors the index never holds. A fragment subset is one segment of
    // a logical index, and its vectors say nothing about the index's, so it
    // records nothing, and so does a build that shuffled no vectors (a
    // train-only model, an all-null column), which has no size to measure. A
    // multivector column records nothing either: a retrain sizes its partitions
    // from the table's rows over the recorded target, and with several vectors
    // to a row a target in vectors would retrain a fraction of the partitions.
    let partition_count_given = matches!(
        params.stages.first(),
        Some(StageParams::Ivf(ivf)) if ivf.num_partitions.is_some() || ivf.centroids.is_some()
    );
    let multivector = is_multivector(dataset, column)?;
    let target_partition_size = explicit_target.or_else(|| {
        (partition_count_given
            && fragment_ids.is_none()
            && !multivector
            && num_partitions > 0
            && summary.num_vectors_shuffled > 0)
            .then(|| summary.num_vectors_shuffled.div_ceil(num_partitions))
    });
    Ok(BuiltVectorSegment {
        files: summary.files,
        target_partition_size,
    })
}

/// Build a Vector Index incrementally using an existing index's IVF model and quantizer
/// This creates a delta index that shares centroids with the source index
#[instrument(level = "debug", skip(dataset, existing_index, frag_reuse_index))]
pub(crate) async fn build_vector_index_incremental(
    dataset: &Dataset,
    column: &str,
    uuid: Uuid,
    params: &VectorIndexParams,
    existing_index: Arc<dyn VectorIndex>,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<VectorIndexBuildSummary> {
    let stages = &params.stages;

    if stages.is_empty() {
        return Err(Error::index(
            "Build Vector Index: must have at least 1 stage".to_string(),
        ));
    };

    let StageParams::Ivf(ivf_params) = &stages[0] else {
        return Err(Error::index(format!(
            "Build Vector Index: invalid stages: {:?}",
            stages
        )));
    };

    let (vector_type, _) = get_vector_type(dataset.schema(), column)?;
    if !utils::vector_shape_supports_metric(&vector_type, params.metric_type) {
        return Err(Error::index(
            "Build Vector Index: multivector type supports only cosine distance".to_string(),
        ));
    }

    // Extract IVF model and quantizer from existing index
    let ivf_model = existing_index.ivf_model().clone();
    let quantizer = existing_index.quantizer();

    // Ensure the number of partitions matches
    let expected_partitions = ivf_params
        .num_partitions
        .unwrap_or(ivf_model.num_partitions());
    if ivf_model.num_partitions() != expected_partitions {
        return Err(Error::index(format!(
            "Number of partitions mismatch: existing index has {} partitions, but params specify {}",
            ivf_model.num_partitions(),
            expected_partitions
        )));
    }

    let format_version = dataset_format_version(dataset);

    let shuffler = create_owned_ivf_shuffler(
        ivf_model.num_partitions(),
        format_version,
        Some(progress.clone()),
    )?;

    let index_dir = dataset.indices_dir().join(uuid.to_string());

    // Determine the index type and build incrementally
    let (sub_index_type, quantization_type) = existing_index.sub_index_type();

    match (sub_index_type, quantization_type) {
        // IVF_FLAT
        (SubIndexType::Flat, QuantizationType::Flat) => {
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, FlatQuantizer> {
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        index_dir,
                        params.metric_type,
                        Some(shuffler),
                        None,
                        None,
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(quantizer.try_into()?),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok(summary);
        }
        (SubIndexType::Flat, QuantizationType::FlatBin) => {
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, FlatBinQuantizer> {
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        index_dir,
                        params.metric_type,
                        Some(shuffler),
                        None,
                        None,
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(quantizer.try_into()?),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok(summary);
        }
        // IVF_PQ
        (SubIndexType::Flat, QuantizationType::Product) => {
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, ProductQuantizer> {
                    transpose_codes: !params.skip_transpose,
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        index_dir,
                        params.metric_type,
                        Some(shuffler),
                        None,
                        None,
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(quantizer.try_into()?),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok(summary);
        }
        // IVF_SQ
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, ScalarQuantizer> {
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        index_dir,
                        params.metric_type,
                        Some(shuffler),
                        None,
                        None,
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(quantizer.try_into()?),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok(summary);
        }
        // IVF_RQ
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            let summary = build_ivf_index(
                &BuildOptions::<FlatIndex, RabitQuantizer> {
                    transpose_codes: !params.skip_transpose,
                    progress: progress.clone(),
                    ..BuildOptions::new(
                        dataset.clone(),
                        column.to_owned(),
                        index_dir,
                        params.metric_type,
                        Some(shuffler),
                        None,
                        None,
                        (),
                        frag_reuse_index,
                    )
                },
                &mut BuildInput {
                    update: None,
                    ivf: Some(ivf_model),
                    quantizer: Some(quantizer.try_into()?),
                    vectors: VectorInput::Dataset,
                },
                Vec::new(),
            )
            .await?;
            return Ok(summary);
        }
        // IVF_HNSW variants
        (SubIndexType::Hnsw, quantization_type) => {
            let StageParams::Hnsw(hnsw_params) = &stages[1] else {
                return Err(Error::index(format!(
                    "Build Vector Index: HNSW index missing HNSW params in stages: {:?}",
                    stages
                )));
            };

            match quantization_type {
                QuantizationType::Flat => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatQuantizer> {
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                index_dir,
                                params.metric_type,
                                Some(shuffler),
                                None,
                                None,
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(quantizer.try_into()?),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok(summary);
                }
                QuantizationType::FlatBin => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, FlatBinQuantizer> {
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                index_dir,
                                params.metric_type,
                                Some(shuffler),
                                None,
                                None,
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(quantizer.try_into()?),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok(summary);
                }
                QuantizationType::Product => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, ProductQuantizer> {
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                index_dir,
                                params.metric_type,
                                Some(shuffler),
                                None,
                                None,
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(quantizer.try_into()?),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok(summary);
                }
                QuantizationType::Scalar => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, ScalarQuantizer> {
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                index_dir,
                                params.metric_type,
                                Some(shuffler),
                                None,
                                None,
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(quantizer.try_into()?),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok(summary);
                }
                QuantizationType::Rabit => {
                    let summary = build_ivf_index(
                        &BuildOptions::<HNSW, RabitQuantizer> {
                            progress: progress.clone(),
                            ..BuildOptions::new(
                                dataset.clone(),
                                column.to_owned(),
                                index_dir,
                                params.metric_type,
                                Some(shuffler),
                                None,
                                None,
                                hnsw_params.clone(),
                                frag_reuse_index,
                            )
                        },
                        &mut BuildInput {
                            update: None,
                            ivf: Some(ivf_model),
                            quantizer: Some(quantizer.try_into()?),
                            vectors: VectorInput::Dataset,
                        },
                        Vec::new(),
                    )
                    .await?;
                    return Ok(summary);
                }
            }
        }
    }
}

/// Create a vector index that carries its definition and no data.
///
/// The parameters live in the index's `index_details` and the fragment bitmap
/// is empty, so it covers no rows and has no file to open. `optimize_indices`
/// trains it once the column holds enough vectors.
#[instrument(level = "debug", skip_all)]
pub(crate) async fn build_empty_vector_index(
    dataset: &Dataset,
    column: &str,
    _name: &str,
    _uuid: Uuid,
    params: &VectorIndexParams,
) -> Result<Vec<IndexFile>> {
    validate_vector_index_build_params(dataset, column, params, "Build Empty Vector Index", true)?;
    if matches!(params.stages.first(), Some(StageParams::Ivf(ivf)) if ivf.precomputed_partition_artifact_uri.is_some())
    {
        return Err(Error::invalid_input(
            "precomputed_partition_artifact_uri requires building an index with rows",
        ));
    }
    if matches!(params.stages.last(), Some(StageParams::SQ(sq)) if sq.model.is_some()) {
        return Err(Error::invalid_input(
            "A shared SQ model requires a data build",
        ));
    }
    Ok(Vec::new())
}

#[instrument(level = "debug", skip_all, fields(old_uuid = old_uuid.to_string(), new_uuid = new_uuid.to_string()))]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn remap_vector_index_with_opened_and_budget(
    dataset: Arc<Dataset>,
    column: &str,
    old_uuid: &Uuid,
    new_uuid: &Uuid,
    old_metadata: &IndexMetadata,
    old_index: Arc<dyn VectorIndex>,
    mapping: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
    shared_budget: Option<Arc<bounded_partition_stream::SharedDecodedBudget>>,
) -> Result<Vec<IndexFile>> {
    if let Some(ivf_index) = old_index.as_any().downcast_ref::<IVFIndex>() {
        let file = remap_index_file(
            dataset.as_ref(),
            old_uuid,
            new_uuid,
            old_metadata.dataset_version,
            ivf_index,
            mapping,
            old_metadata.name.clone(),
            column.to_string(),
            // We can safely assume there are no transforms today.  We assert above that the
            // top stage is IVF and IVF does not support transforms between IVF and PQ.  This
            // will be fixed in the future.
            vec![],
        )
        .await?;
        Ok(vec![file])
    } else {
        // it's v3 index
        let files = remap_index_file_v3_with_budget(
            dataset.as_ref(),
            new_uuid,
            old_index,
            mapping,
            column.to_string(),
            owned_fragments,
            shared_budget,
        )
        .await?;
        Ok(files)
    }
}

/// Open the Vector index on dataset, specified by the `uuid`.
#[instrument(level = "debug", skip(dataset, vec_idx, reader))]
pub(crate) async fn open_vector_index(
    dataset: Arc<Dataset>,
    uuid: &Uuid,
    vec_idx: &lance_index::pb::VectorIndex,
    reader: Arc<dyn Reader>,
    metadata_offset: usize,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
) -> Result<Arc<dyn VectorIndex>> {
    let metric_type = pb::VectorMetricType::try_from(vec_idx.metric_type)?.into();

    let mut last_stage: Option<Arc<dyn VectorIndex>> = None;

    let frag_reuse_uuid = crate::index::loading::frag_reuse_cache_scope(&dataset).await;

    for stg in vec_idx.stages.iter().rev() {
        match stg.stage.as_ref() {
            #[allow(unused_variables)]
            Some(Stage::Transform(tf)) => {
                if last_stage.is_none() {
                    return Err(Error::index(format!(
                        "Invalid vector index stages: {:?}",
                        vec_idx.stages
                    )));
                }
            }
            Some(Stage::Ivf(ivf_pb)) => {
                if last_stage.is_none() {
                    return Err(Error::index(format!(
                        "Invalid vector index stages: {:?}",
                        vec_idx.stages
                    )));
                }
                let ivf = IvfModel::try_from(ivf_pb.to_owned())?;
                last_stage = Some(Arc::new(IVFIndex::try_new(
                    *uuid,
                    ivf,
                    reader.clone(),
                    last_stage.unwrap(),
                    metric_type,
                    dataset
                        .index_cache
                        .for_index(uuid, frag_reuse_uuid.as_ref()),
                )?));
            }
            Some(Stage::Pq(pq_proto)) => {
                if last_stage.is_some() {
                    return Err(Error::index(format!(
                        "Invalid vector index stages: {:?}",
                        vec_idx.stages
                    )));
                };
                let pq = ProductQuantizer::from_proto(pq_proto, metric_type)?;
                let num_rows = vec_idx
                    .stages
                    .iter()
                    .filter_map(|stage| match stage.stage.as_ref() {
                        Some(Stage::Ivf(ivf)) => Some(ivf.lengths.iter()),
                        _ => None,
                    })
                    .flatten()
                    .map(|len| *len as usize)
                    .sum();
                let is_packed = pq::stores_packed_codes(&pq, num_rows, metadata_offset);
                let pq_index = PQIndex::new(pq, metric_type, frag_reuse_index.clone());
                last_stage = Some(Arc::new(if is_packed {
                    pq_index
                } else {
                    pq_index.with_unpacked_codes()
                }));
            }
            Some(Stage::Diskann(_)) => {
                return Err(Error::index(
                    "DiskANN support is removed from Lance.".to_string(),
                ));
            }
            _ => {}
        }
    }

    if last_stage.is_none() {
        return Err(Error::index(format!(
            "Invalid index stages: {:?}",
            vec_idx.stages
        )));
    }
    let idx = last_stage.unwrap();
    Ok(idx)
}

/// Open an index file without a HEAD request when the size is already known.
///
/// `file_sizes` maps a file name to its size in bytes (see
/// `IndexMetadata::file_size_map`). If `file_name` is missing, which is the case
/// for older indices that did not record sizes, this falls back to `open`, which
/// issues a HEAD to learn the size.
pub(crate) async fn open_index_file(
    storage: &Storage,
    path: &Path,
    file_name: &str,
    file_sizes: &HashMap<String, u64>,
) -> Result<Box<dyn Reader>> {
    match file_sizes.get(file_name) {
        Some(&size) => storage
            .open_with_size_u64(path, size)
            .await
            .map_err(Into::into),
        None => storage.open(path).await.map_err(Into::into),
    }
}

/// Open an index file for storage inside a long-lived cache entry.
///
/// On local stores a reader keeps its file open, which pins the inode even
/// after cleanup unlinks it. Legacy vector indexes are cached whole, so such a
/// cache entry would hold a descriptor for every index it has seen. Those
/// stores get a [`LazyReader`] instead, which reopens the file per read.
///
/// Other stores hold no descriptor, and their readers cache small files in
/// memory, so they keep the regular reader.
pub(crate) async fn open_cache_reader(
    storage: Arc<Storage>,
    path: &Path,
    file_name: &str,
    file_sizes: &HashMap<String, u64>,
) -> Result<Arc<dyn Reader>> {
    if storage.scheme().starts_with("file") {
        let known_size = file_sizes.get(file_name).copied();
        Ok(Arc::new(LazyReader::new_with_size_u64(
            storage,
            path.clone(),
            known_size,
        )))
    } else {
        Ok(
            open_index_file(storage.as_ref(), path, file_name, file_sizes)
                .await?
                .into(),
        )
    }
}

#[instrument(
    level = "debug",
    skip(dataset, index_meta, reader),
    fields(uuid = %index_meta.uuid)
)]
pub(crate) async fn open_vector_index_v2(
    dataset: Arc<Dataset>,
    column: &str,
    index_meta: &IndexMetadata,
    reader: V1FileReader,
    frag_reuse_index: Option<Arc<CompactFragReuseIndex>>,
) -> Result<Arc<dyn VectorIndex>> {
    let uuid = &index_meta.uuid;
    let index_metadata = reader
        .schema()
        .metadata
        .get(INDEX_METADATA_SCHEMA_KEY)
        .ok_or(Error::index("Index Metadata not found".to_owned()))?;
    let index_metadata: lance_index::IndexMetadata = serde_json::from_str(index_metadata)?;
    let distance_type = DistanceType::try_from(index_metadata.distance_type.as_str())?;

    let frag_reuse_uuid = crate::index::loading::frag_reuse_cache_scope(&dataset).await;
    // From the caller's metadata, not the listing: a segment a commit is
    // about to publish is not listed yet.
    let index_dir = dataset.indice_files_dir(index_meta)?;
    let storage = dataset.storage_for_index(index_meta).await?;
    let file_sizes = index_meta.file_size_map();

    let index: Arc<dyn VectorIndex> = match index_metadata.index_type.as_str() {
        "IVF_HNSW_PQ" => {
            let aux_path = index_dir
                .clone()
                .join(uuid.to_string())
                .join(INDEX_AUXILIARY_FILE_NAME);
            // The cached index keeps this reader alive, so it must not pin an
            // open descriptor (see [`open_cache_reader`]).
            let aux_reader = open_cache_reader(
                storage.clone(),
                &aux_path,
                INDEX_AUXILIARY_FILE_NAME,
                &file_sizes,
            )
            .await?;

            let ivf_data = IvfModel::load(&reader).await?;
            let options = HNSWIndexOptions { use_residual: true };
            let hnsw = HNSWIndex::<ProductQuantizer>::try_new(
                reader.object_reader.clone(),
                aux_reader,
                options,
            )
            .await?;
            let pb_ivf = pb::Ivf::try_from(&ivf_data)?;
            let ivf = IvfModel::try_from(pb_ivf)?;

            Arc::new(IVFIndex::try_new(
                *uuid,
                ivf,
                reader.object_reader.clone(),
                Arc::new(hnsw),
                distance_type,
                dataset
                    .index_cache
                    .for_index(uuid, frag_reuse_uuid.as_ref()),
            )?)
        }

        "IVF_HNSW_SQ" => {
            let aux_path = index_dir
                .clone()
                .join(uuid.to_string())
                .join(INDEX_AUXILIARY_FILE_NAME);
            let aux_reader = open_cache_reader(
                storage.clone(),
                &aux_path,
                INDEX_AUXILIARY_FILE_NAME,
                &file_sizes,
            )
            .await?;

            let ivf_data = IvfModel::load(&reader).await?;
            let options = HNSWIndexOptions {
                use_residual: false,
            };

            let hnsw = HNSWIndex::<ScalarQuantizer>::try_new(
                reader.object_reader.clone(),
                aux_reader,
                options,
            )
            .await?;
            let pb_ivf = pb::Ivf::try_from(&ivf_data)?;
            let ivf = IvfModel::try_from(pb_ivf)?;

            Arc::new(IVFIndex::try_new(
                *uuid,
                ivf,
                reader.object_reader.clone(),
                Arc::new(hnsw),
                distance_type,
                dataset
                    .index_cache
                    .for_index(uuid, frag_reuse_uuid.as_ref()),
            )?)
        }

        index_type => {
            if let Some(ext) = dataset
                .session
                .index_extensions
                .get(&(IndexType::Vector, index_type.to_string()))
            {
                ext.clone()
                    .to_vector()
                    .ok_or(Error::internal(
                        "unable to cast index extension to vector".to_string(),
                    ))?
                    .load_index(dataset.clone(), column, uuid, reader)
                    .await?
            } else {
                return Err(Error::index(format!(
                    "Unsupported index type: {}",
                    index_metadata.index_type
                )));
            }
        }
    };

    Ok(index)
}

/// Initialize a vector index from a source dataset
/// This will reuse the centroids from the source dataset,
/// making the new indices basically a "delta index" of the source dataset,
/// until the new dataset fully retains the index.
pub async fn initialize_vector_index(
    target_dataset: &mut Dataset,
    source_dataset: &Dataset,
    source_index: &IndexMetadata,
    field_names: &[&str],
) -> Result<()> {
    lance_index::resources::admission::check_unscoped_index_build("initialize vector index")?;
    if field_names.is_empty() || field_names.len() > 1 {
        return Err(Error::index(format!(
            "Unsupported fields for vector index: {:?}",
            field_names
        )));
    }

    // Vector indices currently support only single fields, use the first one
    let column_name = field_names[0];

    let source_vector_index = source_dataset
        .open_vector_index(column_name, &source_index.uuid, &NoOpMetricsCollector)
        .await?;

    let metric_type = source_vector_index.metric_type();
    let ivf_model = source_vector_index.ivf_model();
    let quantizer = source_vector_index.quantizer();
    let (sub_index_type, quantization_type) = source_vector_index.sub_index_type();
    let ivf_params = derive_ivf_params(ivf_model);

    let params = match (sub_index_type, quantization_type) {
        (SubIndexType::Flat, QuantizationType::Flat)
        | (SubIndexType::Flat, QuantizationType::FlatBin) => {
            VectorIndexParams::with_ivf_flat_params(metric_type, ivf_params)
        }
        (SubIndexType::Flat, QuantizationType::Product) => {
            let pq_quantizer: ProductQuantizer = quantizer.try_into()?;
            let pq_params = derive_pq_params(&pq_quantizer);
            VectorIndexParams::with_ivf_pq_params(metric_type, ivf_params, pq_params)
        }
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            let sq_quantizer: ScalarQuantizer = quantizer.try_into()?;
            let sq_params = derive_sq_params(&sq_quantizer);
            VectorIndexParams::with_ivf_sq_params(metric_type, ivf_params, sq_params)
        }
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            let rabit_quantizer: RabitQuantizer = quantizer.try_into()?;
            let rabit_params = derive_rabit_params(&rabit_quantizer);
            VectorIndexParams::with_ivf_rq_params(metric_type, ivf_params, rabit_params)
        }
        (SubIndexType::Hnsw, quantization_type) => {
            let hnsw_params = derive_hnsw_params(source_vector_index.as_ref());
            match quantization_type {
                QuantizationType::Flat | QuantizationType::FlatBin => {
                    VectorIndexParams::ivf_hnsw(metric_type, ivf_params, hnsw_params)
                }
                QuantizationType::Product => {
                    let pq_quantizer: ProductQuantizer = quantizer.try_into()?;
                    let pq_params = derive_pq_params(&pq_quantizer);
                    VectorIndexParams::with_ivf_hnsw_pq_params(
                        metric_type,
                        ivf_params,
                        hnsw_params,
                        pq_params,
                    )
                }
                QuantizationType::Scalar => {
                    let sq_quantizer: ScalarQuantizer = quantizer.try_into()?;
                    let sq_params = derive_sq_params(&sq_quantizer);
                    VectorIndexParams::with_ivf_hnsw_sq_params(
                        metric_type,
                        ivf_params,
                        hnsw_params,
                        sq_params,
                    )
                }
                QuantizationType::Rabit => {
                    let rabit_quantizer: RabitQuantizer = quantizer.try_into()?;
                    let rabit_params = derive_rabit_params(&rabit_quantizer);
                    VectorIndexParams::with_ivf_hnsw_rq_params(
                        metric_type,
                        ivf_params,
                        hnsw_params,
                        rabit_params,
                    )
                }
            }
        }
    };

    let new_uuid = Uuid::new_v4();
    let frag_reuse_index = target_dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await?;

    let summary = build_vector_index_incremental(
        target_dataset,
        column_name,
        new_uuid,
        &params,
        source_vector_index,
        frag_reuse_index,
        noop_progress(),
    )
    .await?;

    let field = target_dataset.schema().field(column_name).ok_or_else(|| {
        Error::index(format!(
            "Column '{}' not found in target dataset",
            column_name
        ))
    })?;

    let fragment_bitmap = Some(target_dataset.table_state.fragment_bitmap.as_ref().clone());

    let mut new_idx = IndexMetadata {
        uuid: new_uuid,
        name: source_index.name.clone(),
        fields: vec![field.id],
        covering_fields: vec![],
        dataset_version: target_dataset.manifest.version,
        fragment_bitmap,
        index_details: source_index.index_details.clone(),
        // The build above wrote the target dataset's rows, so the segment
        // stores the identities that build chose. Copying the source's
        // version instead would label them by a dataset they never came from
        // -- a source without stable row ids initializing a target with them
        // would announce row ids over stored addresses.
        index_version: vector_index_version_for(target_dataset, params.index_type(), &params)
            as i32,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        files: Some(summary.files),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    new_idx.minor_version = crate::index::segment::written_minor_version(&new_idx);

    let transaction = Transaction::new(
        target_dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![new_idx],
            removed_indices: vec![],
        },
        None,
    );

    target_dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;

    Ok(())
}

/// Create IVF build parameters for delta index creation from an existing IVF model
/// TODO: support deriving all the original parameters
fn derive_ivf_params(ivf_model: &IvfModel) -> IvfBuildParams {
    IvfBuildParams {
        num_partitions: Some(ivf_model.num_partitions()),
        target_partition_size: None,
        max_iters: 50, // Default
        centroids: ivf_model.centroids.clone().map(Arc::new),
        #[allow(deprecated)]
        retrain: false, // Don't retrain since we have centroids
        sample_rate: 256, // Default
        streaming_sample_rate: None,
        streaming_coreset_rate: None,
        streaming_refine_passes: 0,
        kmeans_algorithm: Default::default(),
        precomputed_partitions_file: None,
        precomputed_shuffle_buffers: None,
        precomputed_partition_artifact_uri: None,
        shuffle_partition_batches: 1024 * 10, // Default
        shuffle_partition_concurrency: 2,     // Default
        storage_options: None,
        merge_write_pipeline_depth: 0, // Default
    }
}

/// Create PQ build parameters from a ProductQuantizer
/// TODO: support consistently deriving all the original parameters
fn derive_pq_params(pq_quantizer: &ProductQuantizer) -> PQBuildParams {
    PQBuildParams {
        num_sub_vectors: pq_quantizer.num_sub_vectors,
        num_bits: pq_quantizer.num_bits as usize,
        max_iters: 50,   // Default
        kmeans_redos: 1, // Default
        kmeans_algorithm: Default::default(),
        codebook: Some(Arc::new(pq_quantizer.codebook.clone())),
        sample_rate: 256, // Default
    }
}

/// Create SQ build parameters from a ScalarQuantizer
/// TODO: support consistently deriving all the original parameters
fn derive_sq_params(sq_quantizer: &ScalarQuantizer) -> SQBuildParams {
    SQBuildParams {
        num_bits: sq_quantizer.num_bits(),
        ..Default::default()
    }
}

/// Create Rabit build parameters from a RabitQuantizer
/// TODO: support consistently deriving all the original parameters
fn derive_rabit_params(rabit_quantizer: &RabitQuantizer) -> RQBuildParams {
    RQBuildParams {
        num_bits: rabit_quantizer.num_bits(),
        rotation_type: rabit_quantizer.rotation_type(),
        rotation: None,
    }
}

/// Extract HNSW build parameters from the source vector index statistics.
/// Returns default parameters if extraction fails.
/// TODO: support consistently deriving all the original parameters
pub(crate) fn derive_hnsw_params(source_index: &dyn VectorIndex) -> HnswBuildParams {
    let default_params = HnswBuildParams {
        max_level: 4,
        m: 20,
        ef_construction: 100,
        prefetch_distance: None,
    };

    let Ok(stats) = source_index.statistics() else {
        return default_params;
    };

    let Some(sub_index) = stats.get("sub_index") else {
        return default_params;
    };

    // Extract HNSW parameters from sub_index.params
    if let Some(params) = sub_index.get("params") {
        let max_level = params
            .get("max_level")
            .and_then(|v| v.as_u64())
            .map(|v| v as u16)
            .unwrap_or(4);
        let m = params
            .get("m")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(20);
        let ef_construction = params
            .get("ef_construction")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(100);
        let prefetch_distance = params
            .get("prefetch_distance")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        return HnswBuildParams {
            max_level,
            m,
            ef_construction,
            prefetch_distance,
        };
    }

    default_params
}

fn vector_index_type(index: &dyn VectorIndex) -> IndexType {
    match index.sub_index_type() {
        (SubIndexType::Flat, QuantizationType::Flat | QuantizationType::FlatBin) => {
            IndexType::IvfFlat
        }
        (SubIndexType::Flat, QuantizationType::Product) => IndexType::IvfPq,
        (SubIndexType::Flat, QuantizationType::Scalar) => IndexType::IvfSq,
        (SubIndexType::Flat, QuantizationType::Rabit) => IndexType::IvfRq,
        (SubIndexType::Hnsw, QuantizationType::Flat | QuantizationType::FlatBin) => {
            IndexType::IvfHnswFlat
        }
        (SubIndexType::Hnsw, QuantizationType::Product) => IndexType::IvfHnswPq,
        (SubIndexType::Hnsw, QuantizationType::Scalar) => IndexType::IvfHnswSq,
        (SubIndexType::Hnsw, QuantizationType::Rabit) => IndexType::IvfHnswRq,
    }
}

/// Derive structural build parameters for a new, independently trained segment.
///
/// Learned IVF centroids, quantizer codebooks, and rotations are deliberately
/// omitted so the new segment is valid for its own fragment set.
pub(crate) fn fresh_vector_segment_params(
    metadata: &IndexMetadata,
    index: &dyn VectorIndex,
) -> Result<VectorIndexParams> {
    if let Some(params) = metadata
        .index_details
        .as_deref()
        .and_then(details::vector_params_from_details)
        && params.metric_type == index.metric_type()
        && params.index_type() == vector_index_type(index)
    {
        return Ok(params);
    }

    let mut ivf_params = derive_ivf_params(index.ivf_model());
    ivf_params.centroids = None;
    #[allow(deprecated)]
    {
        ivf_params.retrain = false;
    }

    let metric_type = index.metric_type();
    let quantizer = index.quantizer();
    Ok(match index.sub_index_type() {
        (SubIndexType::Flat, QuantizationType::Flat | QuantizationType::FlatBin) => {
            VectorIndexParams::with_ivf_flat_params(metric_type, ivf_params)
        }
        (SubIndexType::Flat, QuantizationType::Product) => {
            let quantizer: ProductQuantizer = quantizer.try_into()?;
            let mut pq_params = derive_pq_params(&quantizer);
            pq_params.codebook = None;
            VectorIndexParams::with_ivf_pq_params(metric_type, ivf_params, pq_params)
        }
        (SubIndexType::Flat, QuantizationType::Scalar) => {
            let quantizer: ScalarQuantizer = quantizer.try_into()?;
            VectorIndexParams::with_ivf_sq_params(
                metric_type,
                ivf_params,
                derive_sq_params(&quantizer),
            )
        }
        (SubIndexType::Flat, QuantizationType::Rabit) => {
            let quantizer: RabitQuantizer = quantizer.try_into()?;
            VectorIndexParams::with_ivf_rq_params(
                metric_type,
                ivf_params,
                derive_rabit_params(&quantizer),
            )
        }
        (SubIndexType::Hnsw, QuantizationType::Flat | QuantizationType::FlatBin) => {
            VectorIndexParams::ivf_hnsw(metric_type, ivf_params, derive_hnsw_params(index))
        }
        (SubIndexType::Hnsw, QuantizationType::Product) => {
            let quantizer: ProductQuantizer = quantizer.try_into()?;
            let mut pq_params = derive_pq_params(&quantizer);
            pq_params.codebook = None;
            VectorIndexParams::with_ivf_hnsw_pq_params(
                metric_type,
                ivf_params,
                derive_hnsw_params(index),
                pq_params,
            )
        }
        (SubIndexType::Hnsw, QuantizationType::Scalar) => {
            let quantizer: ScalarQuantizer = quantizer.try_into()?;
            VectorIndexParams::with_ivf_hnsw_sq_params(
                metric_type,
                ivf_params,
                derive_hnsw_params(index),
                derive_sq_params(&quantizer),
            )
        }
        (SubIndexType::Hnsw, QuantizationType::Rabit) => {
            let quantizer: RabitQuantizer = quantizer.try_into()?;
            VectorIndexParams::with_ivf_hnsw_rq_params(
                metric_type,
                ivf_params,
                derive_hnsw_params(index),
                derive_rabit_params(&quantizer),
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{Dataset, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use arrow_array::types::{Float32Type, Int8Type, Int32Type};
    use arrow_array::{
        Array, FixedSizeListArray, Float16Array, Float32Array, Int8Array, Int32Array, RecordBatch,
        RecordBatchIterator,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType as ArrowDataType, Field, Schema as ArrowSchema};
    use lance_core::utils::row_addr_remap::GroupInput;
    use lance_core::utils::tempfile::{TempStdDir, TempStrDir};
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_file::writer::FileWriterOptions;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::ivf::builder::IvfBuildParams;
    use lance_index::vector::kmeans::KMeansAlgorithm;
    use lance_linalg::distance::MetricType;
    use roaring::RoaringTreemap;

    #[rstest::rstest]
    #[case::pq(QuantizationType::Product, MetricType::L2)]
    #[case::rq_l2(QuantizationType::Rabit, MetricType::L2)]
    #[case::rq_dot(QuantizationType::Rabit, MetricType::Dot)]
    #[tokio::test]
    async fn test_supported_int8_index_recall(
        #[case] quantization: QuantizationType,
        #[case] metric: MetricType,
        #[values(false, true)] with_hnsw: bool,
    ) {
        const DIM: usize = 8;
        const K: usize = 5;
        let mut dataset = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Int8Type>((DIM as u32).into()))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(32))
            .await
            .unwrap();
        let ivf = IvfBuildParams::new(2);
        let pq = PQBuildParams {
            num_bits: 4,
            num_sub_vectors: 4,
            ..Default::default()
        };
        let params = match (quantization, with_hnsw) {
            (QuantizationType::Product, false) => {
                VectorIndexParams::with_ivf_pq_params(metric, ivf, pq)
            }
            (QuantizationType::Product, true) => VectorIndexParams::with_ivf_hnsw_pq_params(
                metric,
                ivf,
                HnswBuildParams::default(),
                pq,
            ),
            (_, false) => {
                VectorIndexParams::with_ivf_rq_params(metric, ivf, RQBuildParams::default())
            }
            (_, true) => VectorIndexParams::with_ivf_hnsw_rq_params(
                metric,
                ivf,
                HnswBuildParams::default(),
                RQBuildParams::default(),
            ),
        };
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();
        let batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let values: Vec<f32> = batch["vector"]
            .as_fixed_size_list()
            .values()
            .as_primitive::<Int8Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect();
        let row_ids = batch["_rowid"].as_primitive::<arrow_array::types::UInt64Type>();
        let mut hits = 0;
        for key in values.as_chunks::<DIM>().0.iter().take(4) {
            let mut expected: Vec<_> = values
                .as_chunks::<DIM>()
                .0
                .iter()
                .zip(row_ids.values())
                .map(|(vector, &row_id)| {
                    let distance: f32 = if metric == MetricType::L2 {
                        vector.iter().zip(key).map(|(v, q)| (v - q).powi(2)).sum()
                    } else {
                        -vector.iter().zip(key).map(|(v, q)| v * q).sum::<f32>()
                    };
                    (row_id, distance)
                })
                .collect();
            expected.sort_by(|a, b| a.1.total_cmp(&b.1));
            let expected: Vec<_> = expected[..K].iter().map(|(id, _)| *id).collect();
            let query = Int8Array::from(key.iter().map(|&value| value as i8).collect::<Vec<_>>());
            let mut scanner = dataset.scan();
            scanner
                .nearest("vector", &query, K)
                .unwrap()
                .distance_metric(metric)
                .nprobes(2)
                .ef(64)
                .with_row_id();
            assert!(
                scanner
                    .explain_plan(false)
                    .await
                    .unwrap()
                    .contains("ANNSubIndex")
            );
            let result = scanner.try_into_batch().await.unwrap();
            hits += result["_rowid"]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .filter(|id| expected.contains(id))
                .count();
        }
        assert!(hits as f32 / (4 * K) as f32 >= 0.5, "hits={hits}");
    }

    #[rstest::rstest]
    #[case::flat(VectorIndexParams::ivf_flat(1, MetricType::L2))]
    #[case::pq_cosine(VectorIndexParams::ivf_pq(1, 8, 2, MetricType::Cosine, 1))]
    #[case::pq_dot(VectorIndexParams::ivf_pq(1, 8, 2, MetricType::Dot, 1))]
    #[case::rq_cosine(VectorIndexParams::ivf_rq(1, 5, MetricType::Cosine))]
    #[tokio::test]
    async fn test_create_index_rejects_unsupported_int8_before_training(
        #[case] params: VectorIndexParams,
        #[values(false, true)] train: bool,
    ) {
        let mut dataset = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Int8Type>(8_u32.into()))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await
            .unwrap();
        // Too few rows to train PQ: unsupported requests must still fail rather
        // than being recorded as deferred index definitions.
        let err = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .train(train)
            .execute_uncommitted()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains(&params.index_type().to_string()),
            "{message}"
        );
        assert!(
            message.contains(&params.metric_type.to_string()),
            "{message}"
        );
        assert!(message.contains("Int8"), "{message}");
    }

    #[tokio::test]
    async fn test_nullable_vector_count_stops_at_threshold() {
        const ROWS: usize = 16 * 1024;
        const DIM: usize = 16;
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((0..ROWS * DIM).map(|i| i as f32)),
            DIM as i32,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            vectors.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vectors)]).unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1024,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 16);

        dataset.table_state.storage.io_stats_incremental();
        let counted = count_trainable_vectors(&dataset, "vec", ROWS, 256)
            .await
            .unwrap();
        let bounded_reads = dataset.table_state.storage.io_stats_incremental();
        assert!((256..ROWS).contains(&counted), "counted {counted}");

        assert_eq!(
            count_trainable_vectors(&dataset, "vec", ROWS, usize::MAX)
                .await
                .unwrap(),
            ROWS
        );
        let full_reads = dataset.table_state.storage.io_stats_incremental();
        assert!(
            bounded_reads.read_bytes < full_reads.read_bytes / 2,
            "threshold check read {} bytes; full count read {} bytes",
            bounded_reads.read_bytes,
            full_reads.read_bytes
        );
    }

    #[rstest::rstest]
    #[case::all_valid(64, 1)]
    #[case::sparse(64, 4)]
    #[case::all_null(64, 0)]
    #[case::empty(0, 1)]
    #[tokio::test]
    async fn test_nullable_vector_count_nulls_and_deletions(
        #[case] rows: usize,
        #[case] valid_every: usize,
    ) {
        let valid: Vec<bool> = (0..rows)
            .map(|i| valid_every != 0 && i % valid_every == 0)
            .collect();
        let vectors = FixedSizeListArray::new(
            Arc::new(Field::new("item", ArrowDataType::Float32, false)),
            2,
            Arc::new(Float32Array::from_iter_values(
                (0..rows * 2).map(|i| i as f32),
            )),
            Some(NullBuffer::from(valid.clone())),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", ArrowDataType::Int32, false),
            Field::new("vec", vectors.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..rows as i32)),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 16,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if rows > 0 {
            dataset.delete("id % 5 = 0").await.unwrap();
        }
        let expected = valid
            .iter()
            .enumerate()
            .filter(|(i, valid)| **valid && i % 5 != 0)
            .count();
        let total = dataset.count_rows(None).await.unwrap();
        for enough in [0, 1, 8, usize::MAX] {
            let count = count_trainable_vectors(&dataset, "vec", total, enough)
                .await
                .unwrap();
            if expected < enough {
                assert_eq!(count, expected);
            } else {
                assert!(count >= enough && count <= expected);
            }
            assert_eq!(
                has_vectors_to_train(&dataset, "vec", enough).await.unwrap(),
                expected >= enough
            );
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_build_rejects_hamming_for_rq(
        #[values(false, true)] with_hnsw: bool,
        #[values(false, true)] train: bool,
    ) {
        let dim = 16;
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(dim)),
            )
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(256))
            .await
            .unwrap();

        let (ivf, rq) = (IvfBuildParams::new(2), RQBuildParams::default());
        let params = if with_hnsw {
            let hnsw = HnswBuildParams::default();
            VectorIndexParams::with_ivf_hnsw_rq_params(MetricType::Hamming, ivf, hnsw, rq)
        } else {
            VectorIndexParams::with_ivf_rq_params(MetricType::Hamming, ivf, rq)
        };
        let index_type = params.index_type();
        let err = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .train(train)
            .execute_uncommitted()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string()
                .contains(&format!("{index_type} does not support the hamming metric")),
            "expected the up-front metric rejection, got: {err}"
        );
    }

    /// e-means supports only L2 and cosine. Supplied IVF centroids skip IVF
    /// training, and PQ trains with L2 whatever the metric, so neither trainer
    /// would see the dot metric unless the build checks it first.
    #[rstest::rstest]
    #[case::trained_lloyd(false, KMeansAlgorithm::Lloyd, KMeansAlgorithm::Lloyd, None)]
    #[case::supplied_lloyd(true, KMeansAlgorithm::Lloyd, KMeansAlgorithm::Lloyd, None)]
    #[case::trained_emeans(
        false,
        KMeansAlgorithm::EMeans(Default::default()),
        KMeansAlgorithm::EMeans(Default::default()),
        Some("IVF")
    )]
    #[case::supplied_emeans(
        true,
        KMeansAlgorithm::EMeans(Default::default()),
        KMeansAlgorithm::EMeans(Default::default()),
        Some("IVF")
    )]
    #[case::trained_pq_emeans(
        false,
        KMeansAlgorithm::Lloyd,
        KMeansAlgorithm::EMeans(Default::default()),
        Some("PQ")
    )]
    #[case::supplied_pq_emeans(
        true,
        KMeansAlgorithm::Lloyd,
        KMeansAlgorithm::EMeans(Default::default()),
        Some("PQ")
    )]
    #[tokio::test]
    async fn test_build_ivf_pq_checks_kmeans_algorithm_metric(
        #[case] supply_centroids: bool,
        #[case] ivf_algorithm: KMeansAlgorithm,
        #[case] pq_algorithm: KMeansAlgorithm,
        #[case] rejected_trainer: Option<&str>,
    ) {
        let dim = 8;
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(dim)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(512))
            .await
            .unwrap();

        let mut ivf = if supply_centroids {
            let centroid =
                FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 8]), 8)
                    .unwrap();
            IvfBuildParams::try_with_centroids(1, Arc::new(centroid)).unwrap()
        } else {
            IvfBuildParams::new(1)
        };
        ivf.kmeans_algorithm = ivf_algorithm;
        let pq = PQBuildParams {
            num_sub_vectors: 2,
            num_bits: 4,
            kmeans_algorithm: pq_algorithm,
            ..Default::default()
        };
        let params = VectorIndexParams::with_ivf_pq_params(MetricType::Dot, ivf, pq);
        let result = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await;
        match rejected_trainer {
            None => {
                result.unwrap();
            }
            Some(trainer) => {
                let err = result.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
                assert!(
                    err.to_string().contains(&format!(
                        "{trainer} kmeans_algorithm e-means supports only the l2 and cosine metrics, got dot"
                    )),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn test_vector_params_reject_invalid_rq_num_bits() {
        let params = VectorIndexParams::ivf_rq(1, 0, MetricType::L2);
        let err = params.validate_quantizer_params().unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("IVF_RQ num_bits"), "{err}");
    }

    #[test]
    fn test_ivf_build_params_merge_write_pipeline_depth() {
        let mut params = IvfBuildParams::new(4);
        assert_eq!(params.merge_write_pipeline_depth, 0);
        params.merge_write_pipeline_depth = 8;
        assert_eq!(params.merge_write_pipeline_depth, 8);
    }

    /// Reads of the dataset's store between the start and end of the
    /// `train_quantizer` stage.
    #[derive(Debug, Default)]
    struct TrainQuantizerReads {
        tracker: lance_io::utils::tracking_store::IOTracker,
        read_iops: std::sync::Mutex<Option<u64>>,
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for TrainQuantizerReads {
        async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
            if stage == "train_quantizer" {
                let _ = self.tracker.incremental_stats();
            }
            Ok(())
        }

        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }

        async fn stage_complete(&self, stage: &str) -> Result<()> {
            if stage == "train_quantizer" {
                let reads = self.tracker.incremental_stats().read_iops;
                *self.read_iops.lock().unwrap() = Some(reads);
            }
            Ok(())
        }
    }

    /// With a supplied PQ codebook, training the quantizer needs no data, so
    /// the `train_quantizer` stage must not read the dataset to sample it.
    #[tokio::test]
    async fn test_pq_build_with_codebook_does_not_sample_training_data() {
        const DIM: usize = 8;
        let dataset = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>((DIM as u32).into()),
            )
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1024))
            .await
            .unwrap();

        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM]), DIM as i32)
                .unwrap();
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap();
        let codebook = Arc::new(Float32Array::from(vec![0.0; 16 * DIM]));
        let pq = PQBuildParams::with_codebook(2, 4, codebook);
        let params = VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf, pq);

        let progress = Arc::new(TrainQuantizerReads {
            tracker: dataset.table_state.storage.as_ref().io_tracker().clone(),
            ..Default::default()
        });
        build_vector_index(
            &dataset,
            "vector",
            "vector_idx",
            Uuid::new_v4(),
            &params,
            None,
            progress.clone(),
        )
        .await
        .unwrap();

        assert_eq!(*progress.read_iops.lock().unwrap(), Some(0));
    }

    /// An `Int8` column is quantized as `Float32` residuals, so a supplied
    /// codebook must be `Float32`: the skip-sampling path has to reject any
    /// other type, as the training path does, and still read nothing.
    #[rstest::rstest]
    #[case::f32_codebook_l2(MetricType::L2, DataType::Float32, None)]
    #[case::f16_codebook_l2(
        MetricType::L2,
        DataType::Float16,
        Some("does not match the vector value type")
    )]
    // Cosine is rejected before quantizer training, even with a supplied codebook.
    #[case::f32_codebook_cosine(
        MetricType::Cosine,
        DataType::Float32,
        Some("IVF_PQ does not support the cosine metric")
    )]
    #[tokio::test]
    async fn test_pq_codebook_int8_column_validates_effective_type(
        #[case] metric: MetricType,
        #[case] codebook_type: DataType,
        #[case] expected_err: Option<&str>,
    ) {
        const DIM: usize = 8;
        let dataset = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Int8Type>((DIM as u32).into()))
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(1024))
            .await
            .unwrap();

        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM]), DIM as i32)
                .unwrap();
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap();
        let codebook: Arc<dyn Array> = match codebook_type {
            DataType::Float32 => Arc::new(Float32Array::from(vec![0.0; 16 * DIM])),
            _ => Arc::new(Float16Array::from(vec![half::f16::ZERO; 16 * DIM])),
        };
        let pq = PQBuildParams::with_codebook(2, 4, codebook);
        let params = VectorIndexParams::with_ivf_pq_params(metric, ivf, pq);

        let progress = Arc::new(TrainQuantizerReads {
            tracker: dataset.table_state.storage.as_ref().io_tracker().clone(),
            ..Default::default()
        });
        let _ = progress.tracker.incremental_stats();
        let result = build_vector_index(
            &dataset,
            "vector",
            "vector_idx",
            Uuid::new_v4(),
            &params,
            None,
            progress.clone(),
        )
        .await
        .map(|_| ());

        match expected_err {
            // The quantizer stage completes, and it read nothing.
            None => assert_eq!(*progress.read_iops.lock().unwrap(), Some(0), "{result:?}"),
            // Rejection can precede the quantizer stage entirely.
            Some(msg) => {
                let err = result.unwrap_err();
                assert!(err.to_string().contains(msg), "{err}");
                assert_eq!(progress.tracker.incremental_stats().read_iops, 0);
            }
        }
    }

    #[rstest::rstest]
    #[case::ivf_pq(false)]
    #[case::ivf_hnsw_pq(true)]
    #[tokio::test]
    async fn test_pq_index_build_rejects_hamming(#[case] with_hnsw: bool) {
        const DIM: usize = 8;
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "vector",
                array::rand_vec::<Float32Type>((DIM as u32).into()),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(16))
            .await
            .unwrap();
        let fragment_id = dataset.get_fragments()[0].id() as u32;

        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM]), DIM as i32)
                .unwrap();
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap();
        let codebook = Arc::new(Float32Array::from(vec![0.0; 16 * DIM]));
        let pq = PQBuildParams::with_codebook(2, 4, codebook);
        let params = if with_hnsw {
            VectorIndexParams::with_ivf_hnsw_pq_params(
                MetricType::Hamming,
                ivf,
                HnswBuildParams::default(),
                pq,
            )
        } else {
            VectorIndexParams::with_ivf_pq_params(MetricType::Hamming, ivf, pq)
        };

        let expected = format!(
            "{} does not support the hamming metric",
            params.index_type()
        );
        let deferred = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .train(false)
            .execute_uncommitted()
            .await
            .map(|_| ());
        let whole_table = build_vector_index(
            &dataset,
            "vector",
            "vector_idx",
            Uuid::new_v4(),
            &params,
            None,
            noop_progress(),
        )
        .await
        .map(|_| ());
        let fragment = build_distributed_vector_index(
            &dataset,
            "vector",
            "vector_idx",
            Uuid::new_v4(),
            &params,
            None,
            &[fragment_id],
            noop_progress(),
        )
        .await
        .map(|_| ());

        for (mode, result) in [
            ("deferred", deferred),
            ("whole table", whole_table),
            ("fragment", fragment),
        ] {
            let error = result.expect_err(mode);
            assert!(
                matches!(error, Error::InvalidInput { .. }),
                "{mode}: {error:?}"
            );
            assert!(error.to_string().contains(&expected), "{mode}: {error}");
        }
    }

    /// A build that was handed its codebook has nothing to fit, so the rows
    /// that fitting would have needed are not required of it.
    ///
    /// Without this a caller who supplies both the centroids and the codebook
    /// -- a fully specified index, needing no training data at all -- has the
    /// build deferred and gets an empty index back.
    #[test]
    fn a_supplied_codebook_needs_no_rows_to_train_on() {
        use arrow_array::{FixedSizeListArray, Float32Array};
        use lance_index::vector::pq::PQBuildParams;

        let eight_bit = PQBuildParams {
            num_bits: 8,
            ..Default::default()
        };
        assert_eq!(
            vector_quantizer_minimum_rows(&[StageParams::PQ(eight_bit.clone())]),
            Some(256),
            "fitting an 8-bit codebook needs a row per code"
        );

        let values = Float32Array::from(vec![0.0_f32; 2 * 256 * 4]);
        let codebook = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let supplied = PQBuildParams {
            codebook: Some(Arc::new(codebook)),
            ..eight_bit
        };
        assert_eq!(
            vector_quantizer_minimum_rows(&[StageParams::PQ(supplied)]),
            None,
            "a supplied codebook is the fit, so no rows are needed for it"
        );
    }

    /// A null vector inside a multivector row is not one to train on.
    ///
    /// The row's list length counts it, so counting lengths reports more
    /// trainable vectors than exist -- and this count decides whether there is
    /// enough data to train at all, so erring high is the direction that
    /// trains an index it should have deferred.
    #[tokio::test]
    async fn a_null_vector_inside_a_multivector_row_is_not_trainable() {
        use arrow_array::RecordBatchIterator;
        use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, ListBuilder};

        const DIM: i32 = 2;
        let item = Arc::new(Field::new("item", ArrowDataType::Float32, true));
        let vector = Arc::new(Field::new(
            "item",
            ArrowDataType::FixedSizeList(item, DIM),
            true,
        ));
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "vec",
            ArrowDataType::List(vector),
            true,
        )]));

        // Three rows: two vectors, then one vector and one null, then a null
        // list. Four elements are present; three of them are trainable.
        let mut builder = ListBuilder::new(FixedSizeListBuilder::new(Float32Builder::new(), DIM));
        for row in [
            vec![Some([1.0, 2.0]), Some([3.0, 4.0])],
            vec![Some([5.0, 6.0]), None],
        ] {
            for cell in row {
                match cell {
                    Some(v) => {
                        builder.values().values().append_slice(&v);
                        builder.values().append(true);
                    }
                    None => {
                        builder.values().values().append_slice(&[0.0; DIM as usize]);
                        builder.values().append(false);
                    }
                }
            }
            builder.append(true);
        }
        builder.append(false);
        let array = builder.finish();

        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();
        let dir = TempStrDir::default();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Dataset::write(reader, dir.as_str(), None).await.unwrap();

        let counted = count_trainable_vectors(&dataset, "vec", 3, usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            counted, 3,
            "the null vector in the second row must not be counted"
        );
    }

    #[test]
    fn test_remap_for_owned_fragments_drops_stale_rows() {
        const NUM_OWNED_ROWS: u32 = 1_048_576;
        let owned_addr = |offset| u64::from(RowAddress::new_from_parts(1, offset));
        let moved_addr = |offset| u64::from(RowAddress::new_from_parts(4, offset));
        let stale_addr = u64::from(RowAddress::new_from_parts(2, 0));
        let mapping = Arc::new(
            RowAddrRemap::compact([GroupInput {
                rewritten_old_row_addrs: RoaringTreemap::from_iter(
                    (0..NUM_OWNED_ROWS).map(owned_addr),
                ),
                old_frag_ids: vec![1],
                new_frags: vec![(4, NUM_OWNED_ROWS)],
            }])
            .unwrap(),
        );

        let filtered = remap_for_owned_fragments(
            mapping,
            (0..NUM_OWNED_ROWS)
                .map(owned_addr)
                .chain(std::iter::once(stale_addr)),
            &RoaringBitmap::from_iter([1]),
        );

        assert!(matches!(filtered, RowAddrRemap::Compact(_)));
        assert_eq!(filtered.get(owned_addr(0)), Some(Some(moved_addr(0))));
        assert_eq!(
            filtered.get(owned_addr(NUM_OWNED_ROWS - 1)),
            Some(Some(moved_addr(NUM_OWNED_ROWS - 1)))
        );
        assert_eq!(filtered.get(stale_addr), Some(None));
    }

    /// `open_index_file` skips the HEAD when the size is known and still falls
    /// back to a HEAD for older indices that did not record sizes. A HEAD is
    /// issued as a `get_opts` call with `head = true`, so a proxy store counts
    /// those against the index file.
    ///
    /// Regression test for <https://github.com/lance-format/lance/issues/6944>.
    #[tokio::test]
    async fn test_open_index_file_skips_head_when_size_known() {
        use lance_index::INDEX_FILE_NAME;
        use lance_io::assert_io_eq;
        use lance_io::storage::{StorageParams, StorageRegistry};

        let (store, base) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            "memory:///",
            &StorageParams::default(),
        )
        .await
        .unwrap();

        let path = base.join(INDEX_FILE_NAME);
        // Larger than the block size so size discovery needs a separate HEAD.
        let data = vec![7u8; 2 * store.block_size()];
        store.put(&path, &data).await.unwrap();

        let file_sizes = HashMap::from([(INDEX_FILE_NAME.to_string(), data.len() as u64)]);

        // Size recorded in the manifest, so reading the size issues no HEAD.
        let _ = store.io_stats_incremental(); // reset
        let reader = open_index_file(store.as_ref(), &path, INDEX_FILE_NAME, &file_sizes)
            .await
            .unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), data.len() as u64);
        let stats = store.io_stats_incremental();
        assert_io_eq!(
            stats,
            read_iops,
            0,
            "a known file size must not trigger a HEAD request"
        );

        // Size unknown, as in an older index, so it falls back to a HEAD.
        let _ = store.io_stats_incremental(); // reset
        let reader = open_index_file(store.as_ref(), &path, INDEX_FILE_NAME, &HashMap::new())
            .await
            .unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), data.len() as u64);
        let stats = store.io_stats_incremental();
        assert_io_eq!(
            stats,
            read_iops,
            1,
            "an unknown file size must fall back to exactly one HEAD request"
        );
    }

    /// `open_index_file` looks up sizes in `IndexMetadata::file_size_map()` by
    /// bare file name. This pins that a freshly created HNSW index records both
    /// the main and auxiliary files under those exact names with nonzero sizes,
    /// which is what lets the open path skip the HEAD.
    #[tokio::test]
    async fn test_hnsw_index_records_file_sizes() {
        use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME};

        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());

        let reader = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(8.into()))
            .into_reader_rows(RowCount::from(64), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_hnsw_pq_params(
            MetricType::L2,
            IvfBuildParams {
                num_partitions: Some(2),
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            },
            HnswBuildParams::default()
                .max_level(2)
                .num_edges(4)
                .ef_construction(16),
            PQBuildParams {
                num_sub_vectors: 2,
                num_bits: 4,
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            },
        );
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("hnsw".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        let index = indices.iter().find(|idx| idx.name == "hnsw").unwrap();
        let file_sizes = index.file_size_map();

        assert!(
            file_sizes.get(INDEX_FILE_NAME).copied().unwrap_or(0) > 0,
            "manifest should record a nonzero {INDEX_FILE_NAME} size, got {file_sizes:?}"
        );
        assert!(
            file_sizes
                .get(INDEX_AUXILIARY_FILE_NAME)
                .copied()
                .unwrap_or(0)
                > 0,
            "manifest should record a nonzero {INDEX_AUXILIARY_FILE_NAME} size, got {file_sizes:?}"
        );
    }

    #[tokio::test]
    async fn test_initialize_vector_index_ivf_pq() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Ten partitions, each needing a codebook's worth of vectors.
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(2560), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_PQ index on source
        let params = VectorIndexParams::ivf_pq(10, 8, 16, MetricType::L2, 50);
        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_pq".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_pq")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(300), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_PQ index on target
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "vector_ivf_pq",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![1],
            "Index should be on field 1 (vector)"
        );

        // Verify the index type and parameters match
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = target_vector_index.statistics().unwrap();

        // Check basic index type
        assert_eq!(
            stats.get("index_type").and_then(|v| v.as_str()),
            Some("IVF_PQ"),
            "Index type should be IVF_PQ"
        );

        // Check metric type
        assert_eq!(
            stats.get("metric_type").and_then(|v| v.as_str()),
            Some("l2"),
            "Metric type should be L2"
        );

        // Check number of partitions
        assert_eq!(
            stats.get("num_partitions").and_then(|v| v.as_u64()),
            Some(10),
            "Should have 10 partitions"
        );

        // Verify centroids are shared between source and target indices
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices to compare centroids
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Source and target should have same number of partitions"
        );

        // Verify the centroids are exactly the same (key verification for delta indices)
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length"
            );

            // Compare actual centroid values
            // Since value() returns Arc<dyn Array>, we need to compare the data directly
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                // Convert to the same type for comparison
                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Centroid {} values should be identical between source and target",
                    i
                );
            }
        } else {
            panic!("Both source and target should have centroids");
        }

        // Verify IVF parameters are correctly derived
        let source_ivf_params = derive_ivf_params(source_ivf_model);
        let target_ivf_params = derive_ivf_params(target_ivf_model);
        assert_eq!(
            source_ivf_params.num_partitions, target_ivf_params.num_partitions,
            "IVF num_partitions should match"
        );
        assert_eq!(
            target_ivf_params.num_partitions,
            Some(10),
            "Should have 10 partitions as configured"
        );

        // Verify PQ parameters are correctly derived
        let source_quantizer = source_vector_index.quantizer();
        let target_quantizer = target_vector_index.quantizer();
        let source_pq: ProductQuantizer = source_quantizer.try_into().unwrap();
        let target_pq: ProductQuantizer = target_quantizer.try_into().unwrap();

        let source_pq_params = derive_pq_params(&source_pq);
        let target_pq_params = derive_pq_params(&target_pq);

        assert_eq!(
            source_pq_params.num_sub_vectors, target_pq_params.num_sub_vectors,
            "PQ num_sub_vectors should match"
        );
        assert_eq!(
            source_pq_params.num_bits, target_pq_params.num_bits,
            "PQ num_bits should match"
        );
        assert_eq!(
            target_pq_params.num_sub_vectors, 16,
            "PQ should have 16 sub vectors"
        );
        assert_eq!(target_pq_params.num_bits, 8, "PQ should use 8 bits");

        // Verify the index is functional by performing a search
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(32.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();
        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 10)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 10, "Should return 10 nearest neighbors");
    }

    /// The scratch directory the guard owns has to be gone once the build is
    /// over, or the OS temp dir grows by one shuffled copy of the vector column
    /// per index build.
    ///
    /// The OS temp dir is process-global, so an in-process check cannot
    /// attribute a leftover directory to our own build. This test re-executes
    /// itself in a child process with its temp dir pointed at an isolated dir we
    /// own: the child builds, the parent asserts nothing survives. Same shape as
    /// `index::vector::ivf::io::tests::test_hnsw_pq_scratch_dir_is_not_leaked`,
    /// which covers the legacy partition-staging dir.
    #[test]
    fn test_shuffle_scratch_dir_is_not_leaked() {
        const ROOT_VAR: &str = "LANCE_SHUFFLE_LEAK_TEST_ROOT";

        // Child half: build under the root the parent handed us and let it do the
        // leak detection. The dataset goes outside the temp dir's `.tmp*` namespace
        // so the parent never mistakes it for a leaked scratch directory. Read the
        // value as an `OsString`: with `env::var`, a root that is not valid UTF-8
        // would send the child down the parent branch and have it spawn a child of
        // its own, without end.
        if let Some(root) = std::env::var_os(ROOT_VAR) {
            let root = root
                .into_string()
                .expect("the isolated root must be valid UTF-8");

            // The parent can only scan the directory it owns, so if its temp-dir env
            // vars did not take effect the scan is vacuous and passes no matter what
            // the build does. Fail here instead of reporting a clean run.
            let temp_dir = std::env::temp_dir();
            let canonical = |path: &std::path::Path| {
                path.canonicalize()
                    .unwrap_or_else(|e| panic!("cannot canonicalize {path:?}: {e}"))
            };
            assert_eq!(
                canonical(&temp_dir),
                canonical(std::path::Path::new(&root)),
                "the temp dir was not redirected to the isolated root; temp_dir() is \
                 {temp_dir:?}, root is {root:?}. On Windows 11 and Server 2022 and newer, \
                 `std::env::temp_dir` goes through `GetTempPath2`, which ignores TMP and \
                 TEMP for a process running as SYSTEM; older Windows falls back to \
                 `GetTempPathW`, which honors them.",
            );

            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(async move {
                    let uri = format!("{root}/dataset");
                    let reader = lance_datagen::gen_batch()
                        .col("id", array::step::<Int32Type>())
                        .col("vector", array::rand_vec::<Float32Type>(8.into()))
                        .into_reader_rows(RowCount::from(256), BatchCount::from(1));
                    let mut dataset = Dataset::write(reader, &uri, None).await.unwrap();

                    let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
                    for i in 0..2 {
                        dataset
                            .create_index(
                                &["vector"],
                                IndexType::Vector,
                                Some(format!("vector_idx_{i}")),
                                &params,
                                false,
                            )
                            .await
                            .unwrap();
                    }
                });
            return;
        }

        let isolated_root = TempStdDir::default();
        // libtest names the thread after the running test, so the child's filter
        // cannot drift out of sync with this function's name.
        let this_test = std::thread::current().name().unwrap().to_string();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([&this_test, "--exact", "--nocapture"])
            // `std::env::temp_dir()` reads `TMPDIR` on POSIX and `TMP`/`TEMP` on
            // Windows. Set all three, and let the child confirm the redirect took
            // effect: a child staging into the real temp dir would leave the scan
            // below looking at an empty directory and passing for the wrong reason.
            .env("TMPDIR", isolated_root.as_ref())
            .env("TMP", isolated_root.as_ref())
            .env("TEMP", isolated_root.as_ref())
            .env(ROOT_VAR, isolated_root.as_ref())
            .output()
            .expect("failed to spawn child test process");
        assert!(
            output.status.success(),
            "child build process failed:\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );

        // A filter that matches nothing also exits 0, so confirm the child did the
        // work instead of reporting a clean scan of an untouched directory.
        assert!(
            isolated_root.join("dataset").is_dir(),
            "the child process did not run the build; filter was {this_test:?}"
        );

        // Every scratch dir a build creates sits directly under the child's temp
        // dir and is owned by a guard, so none should survive the child process.
        let leaked: Vec<std::path::PathBuf> = std::fs::read_dir(&isolated_root)
            .expect("read isolated temp root")
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with(".tmp"))
            })
            .collect();

        assert!(
            leaked.is_empty(),
            "vector index build leaked scratch directories under the temp dir: {leaked:?}. \
             `.tmp` is tempfile's default prefix, so one of these may belong to another \
             tempfile user rather than to the shuffler's guard."
        );
    }

    #[tokio::test]
    async fn test_initialize_vector_index_ivf_flat() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with vector column
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(64.into()))
            .into_reader_rows(RowCount::from(300), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_FLAT index on source
        let params = VectorIndexParams::ivf_flat(8, MetricType::Cosine);
        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_flat".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_flat")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(64.into()))
            .into_reader_rows(RowCount::from(300), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_FLAT index on target
        target_dataset
            .start_tracking_index_minor_versions()
            .await
            .unwrap();
        crate::index::segment::test_minor_version::set(1);
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(target_indices[0].minor_version, 1);
        assert_eq!(
            target_indices[0].name, "vector_ivf_flat",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![1],
            "Index should be on field 1 (vector)"
        );

        // Verify the index type and parameters match
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = target_vector_index.statistics().unwrap();

        // Check basic index type
        assert_eq!(
            stats.get("index_type").and_then(|v| v.as_str()),
            Some("IVF_FLAT"),
            "Index type should be IVF_FLAT"
        );

        // Check metric type (Cosine might be stored as "cosine")
        let metric = stats
            .get("metric_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(
            metric == "cosine" || metric == "Cosine",
            "Metric type should be Cosine, got: {}",
            metric
        );

        // Check number of partitions
        assert_eq!(
            stats.get("num_partitions").and_then(|v| v.as_u64()),
            Some(8),
            "Should have 8 partitions"
        );

        // Verify centroids are shared between source and target indices
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices to compare centroids
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Source and target should have same number of partitions"
        );

        // Verify the centroids are exactly the same (key verification for delta indices)
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length"
            );

            // Compare actual centroid values
            // Since value() returns Arc<dyn Array>, we need to compare the data directly
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                // Convert to the same type for comparison
                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Centroid {} values should be identical between source and target",
                    i
                );
            }
        } else {
            panic!("Both source and target should have centroids");
        }

        // Verify IVF parameters are correctly derived
        let source_ivf_params = derive_ivf_params(source_ivf_model);
        let target_ivf_params = derive_ivf_params(target_ivf_model);
        assert_eq!(
            source_ivf_params.num_partitions, target_ivf_params.num_partitions,
            "IVF num_partitions should match"
        );
        assert_eq!(
            target_ivf_params.num_partitions,
            Some(8),
            "Should have 8 partitions as configured"
        );

        // Verify the index is functional
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(64.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();
        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 5, "Should return 5 nearest neighbors");
    }

    #[tokio::test]
    async fn test_build_distributed_invalid_fragment_ids() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());

        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(128), BatchCount::from(1));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let fragments = dataset.fragments();
        assert!(
            !fragments.is_empty(),
            "Dataset should have at least one fragment"
        );
        let max_id = fragments.iter().map(|f| f.id as u32).max().unwrap();
        let invalid_id = max_id + 1000;

        // let params = VectorIndexParams::ivf_flat(4, MetricType::L2);
        let uuid = Uuid::new_v4();

        let mut ivf_params = IvfBuildParams {
            num_partitions: Some(4),
            ..Default::default()
        };
        let dim = utils::get_vector_dim(dataset.schema(), "vector").unwrap();
        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            dim,
            MetricType::L2,
            &ivf_params,
            None,
            noop_progress(),
        )
        .await
        .unwrap();

        // Attach precomputed global centroids to ivf_params for distributed build.
        ivf_params.centroids = ivf_model.centroids.clone().map(Arc::new);

        let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf_params);

        let result = build_distributed_vector_index(
            &dataset,
            "vector",
            "vector_ivf_flat_dist",
            uuid,
            &params,
            None,
            &[invalid_id],
            noop_progress(),
        )
        .await;

        assert!(
            result.is_ok(),
            "Expected Ok for invalid fragment ids, got {:?}",
            result
        );
    }

    /// Distributed builds take the codebook through their own path, so they
    /// need the same value-type check as `create_index`.
    #[tokio::test]
    async fn test_build_distributed_rejects_codebook_of_another_value_type() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());

        let vectors = FixedSizeListArray::try_new_from_values(
            Float16Array::from_iter_values((0..128 * 32).map(|i| half::f16::from_f32(i as f32))),
            32,
        )
        .unwrap();
        let batch =
            RecordBatch::try_from_iter([("vector", Arc::new(vectors) as arrow_array::ArrayRef)])
                .unwrap();
        let schema = batch.schema();
        let dataset = Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), &uri, None)
            .await
            .unwrap();

        let centroids = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![half::f16::ZERO; 2 * 32]),
            32,
        )
        .unwrap();
        let ivf_params = IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap();
        let codebook = Arc::new(Float32Array::from(vec![0.0f32; 256 * 32]));
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            ivf_params,
            PQBuildParams::with_codebook(4, 8, codebook),
        );
        let fragments: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();

        let error = build_distributed_vector_index(
            &dataset,
            "vector",
            "vector_ivf_pq_dist",
            Uuid::new_v4(),
            &params,
            None,
            &fragments,
            noop_progress(),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains(
                "PQ codebook value type Float32 does not match the vector value type Float16"
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_build_distributed_empty_fragment_ids() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());

        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(128), BatchCount::from(1));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let uuid = Uuid::new_v4();
        let mut ivf_params = IvfBuildParams {
            num_partitions: Some(4),
            ..Default::default()
        };
        let dim = utils::get_vector_dim(dataset.schema(), "vector").unwrap();
        let ivf_model = build_ivf_model(
            &dataset,
            "vector",
            dim,
            MetricType::L2,
            &ivf_params,
            None,
            noop_progress(),
        )
        .await
        .unwrap();

        // Attach precomputed global centroids to ivf_params for distributed build.
        ivf_params.centroids = ivf_model.centroids.clone().map(Arc::new);

        let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf_params);

        let result = build_distributed_vector_index(
            &dataset,
            "vector",
            "vector_ivf_flat_dist",
            uuid,
            &params,
            None,
            &[],
            noop_progress(),
        )
        .await;

        assert!(
            result.is_ok(),
            "Expected Ok for empty fragment ids, got {:?}",
            result
        );
    }

    #[tokio::test]
    async fn test_train_ivf_progress_is_emitted_before_completion() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct RecordingProgress {
            train_ivf_complete: AtomicBool,
            saw_train_ivf_progress_before_complete: AtomicBool,
            saw_train_ivf_progress_after_complete: AtomicBool,
        }

        #[lance_derive::async_trait]
        impl IndexBuildProgress for RecordingProgress {
            async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
                Ok(())
            }

            async fn stage_progress(&self, stage: &str, _: u64) -> Result<()> {
                if stage == "train_ivf" {
                    if self.train_ivf_complete.load(Ordering::Relaxed) {
                        self.saw_train_ivf_progress_after_complete
                            .store(true, Ordering::Relaxed);
                    } else {
                        self.saw_train_ivf_progress_before_complete
                            .store(true, Ordering::Relaxed);
                    }
                }
                Ok(())
            }

            async fn stage_complete(&self, stage: &str) -> Result<()> {
                if stage == "train_ivf" {
                    self.train_ivf_complete.store(true, Ordering::Relaxed);
                }
                Ok(())
            }
        }

        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(128), BatchCount::from(1));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let params = VectorIndexParams::ivf_flat(4, MetricType::L2);
        let uuid = Uuid::new_v4();
        let progress = Arc::new(RecordingProgress {
            train_ivf_complete: AtomicBool::new(false),
            saw_train_ivf_progress_before_complete: AtomicBool::new(false),
            saw_train_ivf_progress_after_complete: AtomicBool::new(false),
        });

        build_vector_index(
            &dataset,
            "vector",
            "vector_ivf_flat_progress",
            uuid,
            &params,
            None,
            progress.clone(),
        )
        .await
        .unwrap();

        assert!(
            progress
                .saw_train_ivf_progress_before_complete
                .load(Ordering::Relaxed),
            "expected at least one train_ivf progress event before completion"
        );
        assert!(
            !progress
                .saw_train_ivf_progress_after_complete
                .load(Ordering::Relaxed),
            "found train_ivf progress after completion"
        );
    }

    #[tokio::test]
    async fn test_build_distributed_training_metadata_missing() {
        let test_dir = TempStrDir::default();
        let uri = format!("{}/ds", test_dir.as_str());

        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(128), BatchCount::from(1));
        let dataset = Dataset::write(reader, &uri, None).await.unwrap();

        let params = VectorIndexParams::ivf_flat(4, MetricType::L2);
        let uuid = Uuid::new_v4();

        // Pre-create a malformed global training file that is missing the
        // `lance:global_ivf_centroids` metadata key.
        let out_base = dataset.indices_dir().join(uuid.to_string());
        let training_path = out_base.clone().join("global_training.idx");

        let writer = dataset
            .table_state
            .storage
            .as_ref()
            .create(&training_path)
            .await
            .unwrap();
        let arrow_schema = ArrowSchema::new(vec![Field::new("dummy", ArrowDataType::Int32, true)]);
        let mut v2w = lance_file::versions::create_writer(
            dataset_format_version(&dataset),
            writer,
            lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap(),
            FileWriterOptions::default(),
        )
        .unwrap();
        let empty_batch = RecordBatch::new_empty(Arc::new(arrow_schema));
        v2w.write_batch(&empty_batch).await.unwrap();
        v2w.finish().await.unwrap();

        let fragments = dataset.fragments();
        assert!(
            !fragments.is_empty(),
            "Dataset should have at least one fragment"
        );

        let valid_id = fragments[0].id as u32;
        let result = build_distributed_vector_index(
            &dataset,
            "vector",
            "vector_ivf_flat_dist",
            uuid,
            &params,
            None,
            &[valid_id],
            noop_progress(),
        )
        .await;

        match result {
            Err(Error::Index { message, .. }) => {
                assert!(
                    message.contains("missing precomputed IVF centroids"),
                    "Unexpected error message: {}",
                    message
                );
            }
            Ok(_) => panic!("Expected Error::Index when IVF training metadata is missing, got Ok"),
            Err(e) => panic!(
                "Expected Error::Index when IVF training metadata is missing, got {:?}",
                e
            ),
        }
    }

    #[tokio::test]
    async fn test_initialize_vector_index_empty_dataset() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with vector column
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(300), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_PQ index on source
        let params = VectorIndexParams::ivf_pq(10, 8, 16, MetricType::L2, 50);
        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_pq".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_pq")
            .unwrap();

        // Create EMPTY target dataset with same schema
        let empty_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(0), BatchCount::from(1)); // Empty dataset
        let mut target_dataset = Dataset::write(empty_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_PQ index on empty target
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created even though dataset is empty
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Empty target should have 1 index");
        assert_eq!(
            target_indices[0].name, "vector_ivf_pq",
            "Index name should match"
        );

        // Open both indices to compare centroids
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Empty dataset should still have same number of partitions as source"
        );

        // Verify the centroids are exactly the same even for empty dataset
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length even for empty dataset"
            );

            // Compare actual centroid values
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Empty dataset should have identical centroids from source"
                );
            }
        } else {
            panic!("Both source and empty target should have centroids");
        }

        // Now add data to the target dataset
        let new_data_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        target_dataset.append(new_data_reader, None).await.unwrap();

        // Run optimize_indices to index the newly added data and merge indices
        // We set num_indices_to_merge to a high value to force merging all indices into one
        use lance_index::optimize::OptimizeOptions;
        target_dataset
            .optimize_indices(&OptimizeOptions::merge(10))
            .await
            .unwrap();

        // Reload dataset to get updated index metadata
        let target_dataset = Dataset::open(&target_uri).await.unwrap();

        // Verify we have only one merged index after optimization
        let index_stats = target_dataset
            .index_statistics("vector_ivf_pq")
            .await
            .unwrap();
        let stats_json: serde_json::Value = serde_json::from_str(&index_stats).unwrap();
        assert_eq!(
            stats_json["num_indices"], 1,
            "Should have only 1 merged index after optimize with high num_indices_to_merge"
        );
        assert_eq!(
            stats_json["num_indexed_fragments"], 1,
            "Should have indexed the appended fragment (empty dataset has no fragments)"
        );
        assert_eq!(
            stats_json["num_unindexed_fragments"], 0,
            "All fragments should be indexed after optimization"
        );

        // The index should now work with the new data
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(32.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();

        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            results.num_rows(),
            5,
            "Should return 5 nearest neighbors after optimizing index"
        );

        // Verify that the optimized index still shares centroids with the source
        let target_indices = target_dataset.load_indices().await.unwrap();
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        let target_ivf_model = target_vector_index.ivf_model();

        // Verify centroids are still the same after optimization
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Centroids should remain identical after optimize_indices"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_initialize_vector_index_ivf_sq() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with vector column
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(400), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_SQ index on source
        use lance_index::vector::ivf::IvfBuildParams;
        use lance_index::vector::sq::builder::SQBuildParams;
        let ivf_params = IvfBuildParams::new(6);
        let sq_params = SQBuildParams::default();
        let params = VectorIndexParams::with_ivf_sq_params(MetricType::Dot, ivf_params, sq_params);
        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_sq".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_sq")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(400), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_SQ index on target
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "vector_ivf_sq",
            "Index name should match"
        );
        assert_eq!(
            target_indices[0].fields,
            vec![1],
            "Index should be on field 1 (vector)"
        );

        // Verify the index type and parameters match
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = target_vector_index.statistics().unwrap();

        // Check basic index type
        assert_eq!(
            stats.get("index_type").and_then(|v| v.as_str()),
            Some("IVF_SQ"),
            "Index type should be IVF_SQ"
        );

        // Check metric type (Dot might be stored as "dot")
        let metric = stats
            .get("metric_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(
            metric == "dot" || metric == "Dot",
            "Metric type should be Dot, got: {}",
            metric
        );

        // Check number of partitions
        assert_eq!(
            stats.get("num_partitions").and_then(|v| v.as_u64()),
            Some(6),
            "Should have 6 partitions"
        );

        // Verify centroids are shared between source and target indices
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices to compare centroids
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Source and target should have same number of partitions"
        );

        // Verify the centroids are exactly the same (key verification for delta indices)
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length"
            );

            // Compare actual centroid values
            // Since value() returns Arc<dyn Array>, we need to compare the data directly
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                // Convert to the same type for comparison
                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Centroid {} values should be identical between source and target",
                    i
                );
            }
        } else {
            panic!("Both source and target should have centroids");
        }

        // Verify IVF parameters are correctly derived
        let source_ivf_params = derive_ivf_params(source_ivf_model);
        let target_ivf_params = derive_ivf_params(target_ivf_model);
        assert_eq!(
            source_ivf_params.num_partitions, target_ivf_params.num_partitions,
            "IVF num_partitions should match"
        );
        assert_eq!(
            target_ivf_params.num_partitions,
            Some(6),
            "Should have 6 partitions as configured"
        );

        // Verify SQ parameters are correctly derived
        let source_quantizer = source_vector_index.quantizer();
        let target_quantizer = target_vector_index.quantizer();
        let source_sq: ScalarQuantizer = source_quantizer.try_into().unwrap();
        let target_sq: ScalarQuantizer = target_quantizer.try_into().unwrap();

        let source_sq_params = derive_sq_params(&source_sq);
        let target_sq_params = derive_sq_params(&target_sq);

        assert_eq!(
            source_sq_params.num_bits, target_sq_params.num_bits,
            "SQ num_bits should match"
        );

        // Verify the index is functional by performing a search
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(32.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();
        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 15)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 15, "Should return 15 nearest neighbors");
    }

    #[tokio::test]
    async fn test_initialize_vector_index_ivf_hnsw_pq() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // A 4-bit PQ codebook needs at least 16 training rows.
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(8.into()))
            .into_reader_rows(RowCount::from(64), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_HNSW_PQ index on source with custom HNSW parameters
        let ivf_params = IvfBuildParams {
            num_partitions: Some(2),
            max_iters: 2,
            sample_rate: 2,
            ..Default::default()
        };
        let hnsw_params = HnswBuildParams {
            max_level: 2,
            m: 4,
            ef_construction: 16,
            prefetch_distance: None,
        };
        let pq_params = PQBuildParams {
            num_sub_vectors: 2,
            num_bits: 4,
            max_iters: 2,
            sample_rate: 2,
            ..Default::default()
        };
        let params = VectorIndexParams::with_ivf_hnsw_pq_params(
            MetricType::L2,
            ivf_params,
            hnsw_params,
            pq_params,
        );

        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_hnsw_pq".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_hnsw_pq")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(8.into()))
            .into_reader_rows(RowCount::from(32), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_HNSW_PQ index on target
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "vector_ivf_hnsw_pq",
            "Index name should match"
        );

        // Verify the index type and parameters match
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = target_vector_index.statistics().unwrap();

        // Check basic index type
        assert_eq!(
            stats.get("index_type").and_then(|v| v.as_str()),
            Some("IVF_HNSW_PQ"),
            "Index type should be IVF_HNSW_PQ"
        );

        // Check metric type
        assert_eq!(
            stats.get("metric_type").and_then(|v| v.as_str()),
            Some("l2"),
            "Metric type should be L2"
        );

        // Check number of partitions
        assert_eq!(
            stats.get("num_partitions").and_then(|v| v.as_u64()),
            Some(2),
            "Should have 2 partitions"
        );

        // Verify centroids are shared between source and target indices
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices to compare centroids
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Source and target should have same number of partitions"
        );

        // Verify the centroids are exactly the same (key verification for delta indices)
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length"
            );

            // Compare first centroid to verify they're identical
            let source_centroid = source_centroids.value(0);
            let target_centroid = target_centroids.value(0);

            let source_data = source_centroid
                .as_any()
                .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                .expect("Centroid should be Float32Array");
            let target_data = target_centroid
                .as_any()
                .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                .expect("Centroid should be Float32Array");

            assert_eq!(
                source_data.values(),
                target_data.values(),
                "Centroid values should be identical between source and target"
            );
        } else {
            panic!("Both source and target should have centroids");
        }

        // Check sub_index contains HNSW and PQ information
        let sub_index = stats
            .get("sub_index")
            .and_then(|v| v.as_object())
            .expect("IVF_HNSW_PQ index should have sub_index");

        // Verify PQ parameters
        assert_eq!(
            sub_index.get("nbits").and_then(|v| v.as_u64()),
            Some(4),
            "PQ should use 4 bits"
        );
        assert_eq!(
            sub_index.get("num_sub_vectors").and_then(|v| v.as_u64()),
            Some(2),
            "PQ should have 2 sub vectors"
        );

        // Verify IVF parameters are correctly derived
        let source_ivf_params = derive_ivf_params(source_ivf_model);
        let target_ivf_params = derive_ivf_params(target_ivf_model);
        assert_eq!(
            source_ivf_params.num_partitions, target_ivf_params.num_partitions,
            "IVF num_partitions should match"
        );
        assert_eq!(
            target_ivf_params.num_partitions,
            Some(2),
            "Should have 2 partitions as configured"
        );

        // Verify PQ parameters are correctly derived
        let source_quantizer = source_vector_index.quantizer();
        let target_quantizer = target_vector_index.quantizer();
        let source_pq: ProductQuantizer = source_quantizer.try_into().unwrap();
        let target_pq: ProductQuantizer = target_quantizer.try_into().unwrap();

        let source_pq_params = derive_pq_params(&source_pq);
        let target_pq_params = derive_pq_params(&target_pq);

        assert_eq!(
            source_pq_params.num_sub_vectors, target_pq_params.num_sub_vectors,
            "PQ num_sub_vectors should match"
        );
        assert_eq!(
            source_pq_params.num_bits, target_pq_params.num_bits,
            "PQ num_bits should match"
        );
        assert_eq!(
            target_pq_params.num_sub_vectors, 2,
            "PQ should have 2 sub vectors"
        );
        assert_eq!(target_pq_params.num_bits, 4, "PQ should use 4 bits");

        // Verify HNSW parameters are extracted and used correctly
        let derived_hnsw_params = derive_hnsw_params(target_vector_index.as_ref());
        assert_eq!(
            derived_hnsw_params.max_level, 2,
            "HNSW max_level should be extracted as 2 from source index"
        );
        assert_eq!(
            derived_hnsw_params.m, 4,
            "HNSW m should be extracted as 4 from source index"
        );
        assert_eq!(
            derived_hnsw_params.ef_construction, 16,
            "HNSW ef_construction should be extracted as 16 from source index"
        );

        // Verify the index is functional
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(8.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();
        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 5, "Should return 5 nearest neighbors");
    }

    #[tokio::test]
    async fn test_initialize_vector_index_ivf_hnsw_sq() {
        let test_dir = TempStrDir::default();
        let source_uri = format!("{}/source", test_dir.as_str());
        let target_uri = format!("{}/target", test_dir.as_str());

        // Create source dataset with vector column
        let source_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(300), BatchCount::from(1));
        let mut source_dataset = Dataset::write(source_reader, &source_uri, None)
            .await
            .unwrap();

        // Create IVF_HNSW_SQ index on source with custom HNSW parameters
        let ivf_params = IvfBuildParams {
            num_partitions: Some(6),
            ..Default::default()
        };
        let hnsw_params = HnswBuildParams {
            max_level: 5,
            m: 16,
            ef_construction: 80,
            prefetch_distance: None,
        };
        let sq_params = SQBuildParams {
            num_bits: 8,
            ..Default::default()
        };
        let params = VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::Cosine,
            ivf_params,
            hnsw_params,
            sq_params,
        );

        source_dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_ivf_hnsw_sq".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        // Reload to get updated metadata
        let source_dataset = Dataset::open(&source_uri).await.unwrap();
        let source_indices = source_dataset.load_indices().await.unwrap();
        let source_index = source_indices
            .iter()
            .find(|idx| idx.name == "vector_ivf_hnsw_sq")
            .unwrap();

        // Create target dataset with same schema
        let target_reader = lance_datagen::gen_batch()
            .col("id", array::step::<Int32Type>())
            .col("vector", array::rand_vec::<Float32Type>(32.into()))
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut target_dataset = Dataset::write(target_reader, &target_uri, None)
            .await
            .unwrap();

        // Initialize IVF_HNSW_SQ index on target
        initialize_vector_index(
            &mut target_dataset,
            &source_dataset,
            source_index,
            &["vector"],
        )
        .await
        .unwrap();

        // Verify index was created
        let target_indices = target_dataset.load_indices().await.unwrap();
        assert_eq!(target_indices.len(), 1, "Target should have 1 index");
        assert_eq!(
            target_indices[0].name, "vector_ivf_hnsw_sq",
            "Index name should match"
        );

        // Verify the index type and parameters match
        let target_vector_index = target_dataset
            .open_vector_index("vector", &target_indices[0].uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let stats = target_vector_index.statistics().unwrap();

        // Check basic index type
        assert_eq!(
            stats.get("index_type").and_then(|v| v.as_str()),
            Some("IVF_HNSW_SQ"),
            "Index type should be IVF_HNSW_SQ"
        );

        // Check metric type
        assert_eq!(
            stats.get("metric_type").and_then(|v| v.as_str()),
            Some("cosine"),
            "Metric type should be cosine"
        );

        // Check number of partitions
        assert_eq!(
            stats.get("num_partitions").and_then(|v| v.as_u64()),
            Some(6),
            "Should have 6 partitions"
        );

        // Verify centroids are shared between source and target indices
        let source_vector_index = source_dataset
            .open_vector_index("vector", &source_index.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();

        // Get IVF models from both indices to compare centroids
        let source_ivf_model = source_vector_index.ivf_model();
        let target_ivf_model = target_vector_index.ivf_model();

        // Verify they have the same number of partitions
        assert_eq!(
            source_ivf_model.num_partitions(),
            target_ivf_model.num_partitions(),
            "Source and target should have same number of partitions"
        );

        // Check sub_index contains SQ information
        let sub_index = stats
            .get("sub_index")
            .and_then(|v| v.as_object())
            .expect("IVF_HNSW_SQ index should have sub_index");
        // Verify SQ parameters
        assert_eq!(
            sub_index.get("num_bits").and_then(|v| v.as_u64()),
            Some(8),
            "SQ should use 8 bits"
        );

        // Verify the centroids are exactly the same (key verification for delta indices)
        if let (Some(source_centroids), Some(target_centroids)) =
            (&source_ivf_model.centroids, &target_ivf_model.centroids)
        {
            assert_eq!(
                source_centroids.len(),
                target_centroids.len(),
                "Centroids arrays should have same length"
            );

            // Compare actual centroid values
            // Since value() returns Arc<dyn Array>, we need to compare the data directly
            for i in 0..source_centroids.len() {
                let source_centroid = source_centroids.value(i);
                let target_centroid = target_centroids.value(i);

                // Convert to the same type for comparison
                let source_data = source_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");
                let target_data = target_centroid
                    .as_any()
                    .downcast_ref::<arrow_array::PrimitiveArray<arrow_array::types::Float32Type>>()
                    .expect("Centroid should be Float32Array");

                assert_eq!(
                    source_data.values(),
                    target_data.values(),
                    "Centroid {} values should be identical between source and target",
                    i
                );
            }
        } else {
            panic!("Both source and target should have centroids");
        }

        // Verify IVF parameters are correctly derived
        let source_ivf_params = derive_ivf_params(source_ivf_model);
        let target_ivf_params = derive_ivf_params(target_ivf_model);
        assert_eq!(
            source_ivf_params.num_partitions, target_ivf_params.num_partitions,
            "IVF num_partitions should match"
        );
        assert_eq!(
            target_ivf_params.num_partitions,
            Some(6),
            "Should have 6 partitions as configured"
        );

        // Verify SQ parameters are correctly derived
        let source_quantizer = source_vector_index.quantizer();
        let target_quantizer = target_vector_index.quantizer();
        let source_sq: ScalarQuantizer = source_quantizer.try_into().unwrap();
        let target_sq: ScalarQuantizer = target_quantizer.try_into().unwrap();

        let source_sq_params = derive_sq_params(&source_sq);
        let target_sq_params = derive_sq_params(&target_sq);

        assert_eq!(
            source_sq_params.num_bits, target_sq_params.num_bits,
            "SQ num_bits should match"
        );
        assert_eq!(target_sq_params.num_bits, 8, "SQ should use 8 bits");

        // Verify HNSW parameters are extracted and used correctly
        let derived_hnsw_params = derive_hnsw_params(target_vector_index.as_ref());
        assert_eq!(
            derived_hnsw_params.max_level, 5,
            "HNSW max_level should be extracted as 5 from source index"
        );
        assert_eq!(
            derived_hnsw_params.m, 16,
            "HNSW m should be extracted as 16 from source index"
        );
        assert_eq!(
            derived_hnsw_params.ef_construction, 80,
            "HNSW ef_construction should be extracted as 80 from source index"
        );

        // Verify the index is functional by performing a search
        let query_vector = lance_datagen::gen_batch()
            .anon_col(array::rand_vec::<Float32Type>(32.into()))
            .into_batch_rows(RowCount::from(1))
            .unwrap()
            .column(0)
            .clone();
        let query_vector = query_vector
            .as_any()
            .downcast_ref::<arrow_array::FixedSizeListArray>()
            .unwrap();
        let results = target_dataset
            .scan()
            .nearest("vector", &query_vector.value(0), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 5, "Should return 5 nearest neighbors");
    }

    #[rstest::rstest]
    #[case::hnsw_m_too_small(
        VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams {
                m: 3,
                ..Default::default()
            },
            SQBuildParams::default(),
        ),
        "HnswBuildParams::m must be at least"
    )]
    #[case::hnsw_zero_max_level(
        VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams::default().max_level(0),
            SQBuildParams::default(),
        ),
        "HnswBuildParams::max_level must be greater than 0"
    )]
    #[case::hnsw_ef_construction_below_m(
        VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams {
                m: 8,
                ef_construction: 7,
                ..Default::default()
            },
            SQBuildParams::default(),
        ),
        "HnswBuildParams::ef_construction must be at least m"
    )]
    #[case::pq4_odd_sub_vectors(
        VectorIndexParams::ivf_pq(1, 4, 3, MetricType::L2, 10),
        "num_sub_vectors must be divisible by 2 for num_bits=4"
    )]
    #[case::pq_non_dividing_sub_vectors(
        VectorIndexParams::ivf_pq(1, 8, 5, MetricType::L2, 10),
        "num_sub_vectors must divide vector dimension 12"
    )]
    #[case::pq_unsupported_num_bits(
        VectorIndexParams::ivf_pq(1, 6, 4, MetricType::L2, 10),
        "ProductQuantization: num_bits 6 not supported"
    )]
    #[case::pq_zero_max_iters(
        VectorIndexParams::ivf_pq(1, 4, 4, MetricType::L2, 0),
        "PQ max_iters must be in"
    )]
    #[case::pq_zero_kmeans_redos(
        VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            lance_index::vector::pq::PQBuildParams {
                kmeans_redos: 0,
                ..lance_index::vector::pq::PQBuildParams::new(4, 4)
            },
        ),
        "PQ kmeans_redos must be greater than 0"
    )]
    #[case::pq_zero_sample_rate(
        VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            lance_index::vector::pq::PQBuildParams {
                sample_rate: 0,
                ..lance_index::vector::pq::PQBuildParams::new(4, 4)
            },
        ),
        "PQ sample_rate must be greater than zero"
    )]
    #[case::sq_zero_sample_rate(
        VectorIndexParams::with_ivf_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            SQBuildParams {
                num_bits: 8,
                sample_rate: 0,
                ..Default::default()
            },
        ),
        "SQ sample_rate must be greater than zero"
    )]
    #[case::rq_unaligned_dim(
        VectorIndexParams::ivf_rq(1, 1, MetricType::L2),
        "vector dimension must be divisible by 8 for IVF_RQ"
    )]
    #[case::hnsw_rq_unaligned_dim(
        VectorIndexParams::with_ivf_hnsw_rq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams::default(),
            RQBuildParams::new(1),
        ),
        "vector dimension must be divisible by 8 for IVF_RQ"
    )]
    #[case::ivf_supplied_centroids_zero_sample_rate(
        VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                sample_rate: 0,
                ..IvfBuildParams::try_with_centroids(
                    1,
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(
                            Float32Array::from(vec![0.0; 12]),
                            12,
                        )
                        .unwrap(),
                    ),
                )
                .unwrap()
            },
        ),
        "sample_rate must be positive"
    )]
    #[case::ivf_supplied_centroids_zero_max_iters(
        VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                max_iters: 0,
                ..IvfBuildParams::try_with_centroids(
                    1,
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(
                            Float32Array::from(vec![0.0; 12]),
                            12,
                        )
                        .unwrap(),
                    ),
                )
                .unwrap()
            },
        ),
        "sample_rate must be positive and max_iters must be in"
    )]
    #[case::sq_unsupported_num_bits(
        VectorIndexParams::with_ivf_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            SQBuildParams {
                num_bits: 4,
                ..Default::default()
            },
        ),
        "SQ num_bits must be 8"
    )]
    #[case::rq_unsupported_num_bits(
        VectorIndexParams::ivf_rq(1, 0, MetricType::L2),
        "IVF_RQ num_bits must be in"
    )]
    #[case::ivf_zero_partitions(
        VectorIndexParams::ivf_flat(0, MetricType::L2),
        "num_partitions must be positive"
    )]
    #[case::ivf_zero_target_partition_size(
        VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                target_partition_size: Some(0),
                ..Default::default()
            },
        ),
        "target_partition_size must be greater than zero"
    )]
    #[tokio::test]
    async fn test_untrained_vector_index_rejects_invalid_params(
        #[case] params: VectorIndexParams,
        #[case] expected_err: &str,
    ) {
        let reader = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(12.into()))
            .into_reader_rows(RowCount::from(64), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://invalid_untrained", None)
            .await
            .unwrap();

        let err = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("bad".to_string())
            .train(false)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains(expected_err),
            "expected '{expected_err}' in '{err}'"
        );
        assert!(
            dataset.load_indices().await.unwrap().is_empty(),
            "failed untrained create_index must not commit index metadata"
        );
    }

    #[tokio::test]
    async fn test_untrained_vector_index_valid_params_optimize_succeeds() {
        let reader = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(12.into()))
            .into_reader_rows(RowCount::from(64), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://valid_untrained", None)
            .await
            .unwrap();

        let hnsw_params = VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(1),
            HnswBuildParams {
                m: 4,
                ..Default::default()
            },
            SQBuildParams::default(),
        );
        dataset
            .create_index_builder(&["vector"], IndexType::Vector, &hnsw_params)
            .name("hnsw_ok".to_string())
            .train(false)
            .await
            .unwrap();

        let pq_params = VectorIndexParams::ivf_pq(1, 4, 4, MetricType::L2, 10);
        dataset
            .create_index_builder(&["vector"], IndexType::Vector, &pq_params)
            .name("pq_ok".to_string())
            .train(false)
            .await
            .unwrap();

        dataset
            .optimize_indices(&lance_index::optimize::OptimizeOptions::default())
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 2);
        for index in indices.iter() {
            let indexed_rows = dataset.index_statistics(&index.name).await.unwrap();
            assert!(
                indexed_rows.contains("\"num_indexed_rows\":64"),
                "{indexed_rows}"
            );
        }
    }

    #[tokio::test]
    async fn test_trained_ivf_pq_with_codebook_allows_zero_kmeans_and_sample_rate() {
        let reader = lance_datagen::gen_batch()
            .col("vector", array::rand_vec::<Float32Type>(12.into()))
            .into_reader_rows(RowCount::from(64), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://trained_precomputed_pq", None)
            .await
            .unwrap();

        let codebook = Arc::new(Float32Array::from(vec![0.0f32; 16 * 12]));
        let mut pq = lance_index::vector::pq::PQBuildParams::with_codebook(4, 4, codebook);
        pq.max_iters = 0;
        pq.kmeans_redos = 0;
        pq.sample_rate = 0;
        let params = VectorIndexParams::with_ivf_pq_params(
            MetricType::L2,
            IvfBuildParams {
                sample_rate: 16,
                ..IvfBuildParams::new(1)
            },
            pq,
        );

        dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("pq_precomputed".to_string())
            .train(true)
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
    }
}
