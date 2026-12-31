// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::future::Future;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use arc_swap::ArcSwap;
use arrow_schema::{DataType, Field, Fields};
use datafusion_execution::SendableRecordBatchStream;
use futures::future::BoxFuture;
use lance_core::{
    Result,
    cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache, UnsizedCacheKey, WeakLanceCache},
    deepsize::{Context, DeepSizeOf},
};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::{Path, Storage};

use crate::progress::IndexBuildProgress;
use crate::registry::IndexPluginRegistry;
use crate::scalar::RowIdRemapper;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::{
    CreatedIndex, IndexStore, ScalarIndex,
    expression::{ScalarIndexPlanner, ScalarQueryParser},
};
use lance_encoding::utils::batch::ResourceBatchStream;
use lance_index_core::remapping::BatchRowIdRemapper;
use lance_index_core::resources::IndexBuildResources;
// Re-export training types that were previously defined here
pub use crate::scalar::{TrainingCriteria, TrainingOrdering};

pub const VALUE_COLUMN_NAME: &str = "value";

/// A trait object for plugin-specific training parameters and data requirements.
///
/// Returned by [`BasicTrainer::new_training_request`]. The caller uses
/// [`criteria`](Self::criteria) to prepare the training data stream, then passes
/// the request back to [`BasicTrainer::train_index`], which may downcast
/// it to the plugin-specific concrete type to recover parsed parameters.
pub trait TrainingRequest: std::any::Any + Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn criteria(&self) -> &TrainingCriteria;

    /// Tell the request whether the dataset it will train over uses stable
    /// row ids.
    ///
    /// Every builtin type now trains on physical row addresses regardless, so
    /// most plugins ignore this. It matters only where the *stored layout*
    /// differs between the two cases -- an FTS segment names its document
    /// identity column `_rowaddr` when it keeps its row-address-domain
    /// version, and `_rowid` when it will be relabelled to a legacy version
    /// for older readers, which only happens without stable row ids.
    ///
    /// Called before training; the default does nothing.
    fn set_stable_row_ids(&mut self, _stable_row_ids: bool) {}
}

/// A default training request impl for indexes that don't need any parameters
pub(crate) struct DefaultTrainingRequest {
    criteria: TrainingCriteria,
}

impl DefaultTrainingRequest {
    pub fn new(criteria: TrainingCriteria) -> Self {
        Self { criteria }
    }
}

impl TrainingRequest for DefaultTrainingRequest {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }
}

/// Implemented by indexes that can train on a stream of column data.
///
/// The training process has two stages. In the first stage, the caller provides
/// index parameters and receives a [`TrainingRequest`] that describes what criteria
/// the training data must satisfy (e.g. sort order, row-ID availability). In the
/// second stage, the caller prepares the data accordingly and calls
/// [`train_index`](Self::train_index).
///
/// Any scalar index plugin that builds from a column data stream should implement
/// this trait.
#[async_trait]
pub trait BasicTrainer: Send + Sync {
    /// Creates a new training request from the given parameters.
    ///
    /// The returned request specifies the criteria the training data must satisfy.
    /// It is the caller's responsibility to prepare data that meets those criteria
    /// before calling [`train_index`](Self::train_index).
    fn new_training_request(&self, params: &str, field: &Field)
    -> Result<Box<dyn TrainingRequest>>;

    /// Create and validate an owned-build request before preparing its source.
    /// Nested trainers must use this entry with the same resources. Plugins
    /// whose request construction allocates native state must prepay it here.
    /// The caller accounts the raw parameter text and field schema beforehand.
    ///
    /// ```
    /// # use arrow_schema::Field;
    /// # use lance_core::Result;
    /// # use lance_index::{resources::IndexBuildResources, scalar::registry::BasicTrainer};
    /// # fn example(trainer: &dyn BasicTrainer, field: &Field, resources: &IndexBuildResources) -> Result<()> {
    /// let request = trainer.new_training_request_with_resources("{}", field, resources)?;
    /// # let _ = request;
    /// # Ok(())
    /// # }
    /// ```
    fn new_training_request_with_resources(
        &self,
        params: &str,
        field: &Field,
        resources: &IndexBuildResources,
    ) -> Result<Box<dyn TrainingRequest>> {
        self.check_owned_build_resources(resources)?;
        self.new_training_request(params, field)
    }

    /// Train a new index from a prepared data stream.
    ///
    /// The provided data must fulfill all the criteria returned by
    /// [`new_training_request`](Self::new_training_request). It is the caller's
    /// responsibility to ensure this.
    ///
    /// Returns index details describing the index. These details may be useful for
    /// planning and must be provided when loading the index. It is the caller's
    /// responsibility to store them.
    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex>;

    /// Validate resource support before polling the source or creating output.
    /// Existing plugins retain unrestricted behavior and explicitly decline
    /// bounded execution until they implement the shared accounting contract.
    fn check_build_resources(&self, resources: &IndexBuildResources) -> Result<()> {
        resources.require_unbounded("scalar trainer")
    }

    /// Validate the owned-batch training entry before preparing or polling its
    /// input. This capability is separate from accepting ordinary, unowned
    /// DataFusion streams through [`Self::train_index_with_resources`].
    fn check_owned_build_resources(&self, _resources: &IndexBuildResources) -> Result<()> {
        Err(lance_core::Error::not_supported(
            "scalar trainer has no owned-batch resource implementation",
        ))
    }

    /// Train using the operation's shared resources. Implementations must retain
    /// reservations with all task and buffer owners until their work completes.
    async fn train_index_with_resources(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
        resources: Arc<IndexBuildResources>,
    ) -> Result<CreatedIndex> {
        resources.require_unbounded("scalar trainer with unowned input")?;
        self.check_build_resources(&resources)?;
        self.train_index(data, index_store, request, fragment_ids, progress)
            .await
    }

    /// Train from already-accounted, sorted batches using the same operation
    /// pool. The input must satisfy the request's criteria. Implementations must
    /// preserve owners through CPU work, pending I/O, and final output encoding.
    /// Validate support with [`Self::check_owned_build_resources`] before preparing
    /// input. Plugins without an owned-batch implementation reject this entry.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_core::Result;
    /// # use lance_encoding::utils::batch::ResourceBatchStream;
    /// # use lance_index::{resources::IndexBuildResources, scalar::{IndexStore, registry::{BasicTrainer, TrainingRequest}}, progress::noop_progress};
    /// # async fn train(trainer: &dyn BasicTrainer, data: ResourceBatchStream,
    /// # store: &dyn IndexStore, request: Box<dyn TrainingRequest>, resources: Arc<IndexBuildResources>) -> Result<()> {
    /// trainer.train_owned_batches_with_resources(data, store, request, None,
    ///     noop_progress(), resources).await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn train_owned_batches_with_resources(
        &self,
        _data: ResourceBatchStream,
        _index_store: &dyn IndexStore,
        _request: Box<dyn TrainingRequest>,
        _fragment_ids: Option<Vec<u32>>,
        _progress: Arc<dyn IndexBuildProgress>,
        _resources: Arc<IndexBuildResources>,
    ) -> Result<CreatedIndex> {
        Err(lance_core::Error::not_supported(
            "scalar trainer has no owned-batch resource implementation",
        ))
    }
}

/// Whether a plugin's indices serve ordered search through
/// [`ScalarIndex::as_ordered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexOrderingCapability {
    /// The index cannot stream keys in order.
    Unordered,
    /// The index streams keys in either direction, with nulls first or last.
    Bidirectional,
}

/// What one persisted index segment declares it can answer.
///
/// A planned search records only an index name, and execution opens every
/// segment registered under that name -- across columns -- and asks each one.
/// The planner therefore compares this declaration across all of a name's
/// segments before it routes a predicate to any of them: a query planned from
/// one segment's declaration is handed to every segment the search opens.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryDomain {
    /// The Arrow type of the values the segment's keys were built from.
    pub data_type: DataType,
    /// Everything besides [`Self::data_type`] that makes one predicate mean the
    /// same thing on another segment: the expression the values were extracted
    /// from, the index kind and configuration that keys them, and the versions
    /// that decide how those keys are read.
    ///
    /// Opaque to the planner, which compares it byte for byte. `None` compares
    /// segments on `data_type` alone, preserving the behavior of indices whose
    /// segments are not wrappers that can hold one type for different queries.
    pub identity: Option<Vec<u8>>,
}

/// A trait for scalar index plugins
#[async_trait]
pub trait ScalarIndexPlugin: Send + Sync + std::fmt::Debug {
    /// Returns this plugin's [`BasicTrainer`] implementation, if any.
    ///
    /// Training an index can be a complex process.  For example, a btree index might
    /// be trained using a shuffler from a distributed OLAP system such as
    /// Spark or Ray.  A vector index can be trained by sampling the column to create
    /// a kmeans model and then streaming the vectors to assign partitions.  Encapsulating
    /// the entire set of possible approaches is beyond what this trait can model.
    /// This is especially true because this is a low-level crate with no concept of a table
    /// or a dataset.
    ///
    /// However, in many cases, an index can be trained on a (potentially sorted) stream
    /// of column data.  There is also significant utility in being able to provide users
    /// with a simple generic "create an index" API.
    ///
    /// This method is a compromise.  Indexes that support training on a stream of column
    /// data should override this to return `Some(self)`.  Indexes that need their own
    /// individualized training approaches should return `None` and provide their own
    /// methods for training.
    ///
    /// An index can take both approaches.  Providing a simple (but maybe less
    /// efficient) stream-based trainer while also providing more specialized index
    /// creation methods elsewhere.
    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        None
    }

    /// A short name for the index
    ///
    /// This is a friendly name for display purposes and also can be used as an alias for
    /// the index type URL.  If multiple plugins have the same name, then the first one
    /// found will be used.
    ///
    /// By convention this is MixedCase with no spaces.  When used as an alias, it will be
    /// compared case-insensitively.
    fn name(&self) -> &str;

    /// Returns true if the index returns an exact answer (e.g. not AtMost)
    fn provides_exact_answer(&self) -> bool;

    /// Whether the persisted index described by these details supports remapping.
    ///
    /// This check must not read index files. It describes physical index segments,
    /// not query-time wrappers that combine multiple segments. Details must belong
    /// to this plugin.
    ///
    /// The default returns `true`, which keeps plugins written before this method
    /// existed on the existing load-and-check path. Implementations should return
    /// `Ok(false)` when they can determine the index cannot be remapped, or when
    /// support cannot be determined safely; an error can prevent maintenance.
    ///
    /// ```
    /// # fn example(details: &prost_types::Any) -> lance_core::Result<bool> {
    /// let registry = lance_index::registry::IndexPluginRegistry::with_default_plugins();
    /// let plugin = registry.get_plugin_by_details(details)?;
    /// plugin.can_remap(details)
    /// # }
    /// ```
    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    /// Whether an index with these details serves ordered search through
    /// [`ScalarIndex::as_ordered`], decided without loading the index.
    ///
    /// A loaded index can still return `None` from `as_ordered`, for example
    /// when it spans several segments, or `NotSupported` from `search_ordered`,
    /// for example when its files are out of key order, so a planner must keep
    /// a fallback.
    ///
    /// ```
    /// # use lance_index::pbold;
    /// # use lance_index::scalar::bitmap::BitmapIndexPlugin;
    /// # use lance_index::scalar::btree::BTreeIndexPlugin;
    /// # use lance_index::scalar::registry::{IndexOrderingCapability, ScalarIndexPlugin};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let details = prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default())?;
    /// assert_eq!(
    ///     BTreeIndexPlugin.ordering_capability(&details),
    ///     IndexOrderingCapability::Bidirectional
    /// );
    /// let details = prost_types::Any::from_msg(&pbold::BitmapIndexDetails::default())?;
    /// assert_eq!(
    ///     BitmapIndexPlugin.ordering_capability(&details),
    ///     IndexOrderingCapability::Unordered
    /// );
    /// # Ok(())
    /// # }
    /// ```
    fn ordering_capability(&self, _index_details: &prost_types::Any) -> IndexOrderingCapability {
        IndexOrderingCapability::Unordered
    }

    /// Whether this plugin can return fragment candidates without scanning data.
    fn supports_fragment_pruning(&self) -> bool {
        false
    }

    /// The version of the index plugin
    ///
    /// We assume that indexes are not forwards compatible.  If an index was written with a
    /// newer version than this, it cannot be read
    fn version(&self) -> u32;

    /// Field IDs this index depends on in addition to its query input columns.
    ///
    /// Lance persists these IDs alongside the input columns in the index's
    /// metadata so ordinary schema changes can invalidate the index without
    /// loading its plugin. They are dependencies, not additional query inputs:
    /// for example, an index queried on a list column can depend on selected
    /// fields inside its element struct.
    ///
    /// IDs must be recorded in `index_details` before this method is called.
    /// Return them in a deterministic order, without duplicates or input-column
    /// IDs. This method must not access index files. The default declares no
    /// additional dependencies and preserves existing plugins' input fields.
    ///
    /// ```
    /// # use lance_index::{pbold, scalar::{btree::BTreeIndexPlugin, registry::ScalarIndexPlugin}};
    /// # fn main() -> lance_core::Result<()> {
    /// let details = prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default())?;
    /// assert!(BTreeIndexPlugin.additional_field_ids(&details)?.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    fn additional_field_ids(&self, _index_details: &prost_types::Any) -> Result<Vec<i32>> {
        Ok(Vec::new())
    }

    /// The latest minor version this plugin writes for an index at
    /// `index_version` with these details, or `None` if it no longer writes
    /// that version.
    ///
    /// Raise it with every reader-compatible change to the layout written at
    /// that version, so that segments written before the change are reported
    /// as behind and rebuilt by an upgrade, which keeps their version. A
    /// segment at a version answered `None` is never behind: an upgrade could
    /// not rebuild it without changing its version. This method must not read
    /// index files.
    ///
    /// Required, so that adding an index type is a decision about its minor
    /// version: a new type starts at 0.
    fn current_minor_version(
        &self,
        index_version: u32,
        index_details: &prost_types::Any,
    ) -> Option<u32>;

    /// Whether Lance may maintain this index through `optimize_indices`.
    ///
    /// Return `false` when an external service owns refreshing and merging the
    /// index. Table-wide optimization skips such indices without loading them;
    /// explicitly naming one in an optimization request returns an error.
    /// Creation, deletion, and compaction's fragment-coverage rules are unaffected.
    ///
    /// For example, a statistics plugin maintained by a separate refresh job can
    /// override this method with `fn supports_optimization(&self) -> bool { false }`.
    fn supports_optimization(&self) -> bool {
        true
    }

    /// Returns a new query parser for the index
    ///
    /// Can return None if this index cannot participate in query optimization
    fn new_query_parser(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>>;

    /// The [`QueryDomain`] this index's persisted details declare, if any.
    ///
    /// `index_version` is the segment's own [`IndexMetadata::index_version`],
    /// which a plugin whose versions change query semantics must fold into
    /// [`QueryDomain::identity`].
    ///
    /// This must not read index files: planning calls it for every segment on
    /// every query, including indices whose details never declare a domain.
    ///
    /// [`IndexMetadata::index_version`]: lance_table::format::IndexMetadata::index_version
    fn recorded_query_domain(
        &self,
        _index_details: &prost_types::Any,
        _index_version: u32,
    ) -> Option<QueryDomain> {
        None
    }

    /// Whether the persisted format can supply a missing query domain.
    /// `None` means the plugin does not declare a recovery capability, so
    /// callers may attempt recovery but cannot infer coverage from metadata.
    /// A positive declaration does not guarantee that the files are readable.
    fn query_domain_recovery_support(&self, _index_details: &prost_types::Any) -> Option<bool> {
        None
    }

    /// [`Self::new_query_parser`] for a segment whose persisted details do not
    /// declare the [`QueryDomain`] its keys were built for.
    ///
    /// A wrapper index that omits the type its target was trained on needs
    /// this. The type is still in the target's own files or follows from the
    /// target's training contract, so the answer is a persisted fact rather
    /// than an inference from the query's values. The returned parser must
    /// accept exactly the returned domain, and the planner compares the whole
    /// answer across a name's segments the same way it compares
    /// [`Self::recorded_query_domain`] answers.
    ///
    /// Implementations may read index file metadata but must not read index
    /// data rows: planning calls this for every affected segment on every
    /// query, and a caller that only wants a plan pays for it too.
    ///
    /// `Ok(None)` means this build cannot establish the domain from what is
    /// persisted, which leaves the predicate to the scan. An error is reported
    /// by the planner and also leaves the predicate to the scan: an index that
    /// cannot be planned for is never a reason to fail the query.
    async fn recover_query_domain(
        &self,
        _index_name: String,
        _index_details: &prost_types::Any,
        _index_version: u32,
        _index_store: Arc<dyn IndexStore>,
    ) -> Result<Option<(Box<dyn ScalarQueryParser>, QueryDomain)>> {
        Ok(None)
    }

    /// Returns a planner for an index keyed on more than one column
    ///
    /// `keys` holds the key columns in key order, each named by its field path. The
    /// default returns None, so the index takes no part in query optimization. The
    /// [`ScalarIndexPlanner`] docs have an example planner. Lance never calls this
    /// method for a dataset on legacy V1 storage.
    fn new_planner(
        &self,
        _index_name: String,
        _index_details: &prost_types::Any,
        _keys: &Fields,
    ) -> Option<Box<dyn ScalarIndexPlanner>> {
        None
    }

    /// Load an index from storage
    ///
    /// The index details should match the details that were returned when the index was
    /// originally trained.
    ///
    /// `index_version` is this segment's own persisted format version (its
    /// `IndexMetadata::index_version`), not [`Self::version`] (the plugin's
    /// current maximum). Most plugins have only ever had one on-disk format and
    /// can ignore it; a plugin that has changed its on-disk format over time
    /// (e.g. which domain a stored row identifier is in) uses it to read an
    /// older segment correctly instead of reinterpreting it under the newest
    /// format.
    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>>;

    /// Whether this plugin supports batch row-ID translation while loading its data.
    fn supports_batch_row_id_remapping(&self) -> bool {
        false
    }

    /// Minimum persisted `index_version` at which this plugin's segments store
    /// physical row addresses instead of stable row IDs.
    ///
    /// Return `Some(0)` when every version stores physical row addresses.
    /// Return `None` (the default) when address-domain semantics are not declared
    /// (table-layer maintenance fails closed).
    fn row_address_version(&self) -> Option<u32> {
        None
    }

    /// Whether segments at or above [`Self::row_address_version`] support eager
    /// remapping in place during compaction/rewrite without a full rebuild.
    fn supports_eager_remap(&self) -> bool {
        false
    }

    /// Whether this plugin provides an N:1 multi-segment merge primitive during
    /// `optimize_indices`.
    fn supports_merge(&self) -> bool {
        false
    }

    /// Whether uncommitted v0 staged builds of this plugin can translate retired
    /// source fragments via the compact fragment-reuse index.
    fn supports_staged_v0_translation(&self) -> bool {
        self.supports_batch_row_id_remapping()
    }

    /// Whether old-data filters during incremental merge/update key rows by
    /// physical address rather than stable row ID.
    fn old_data_address_domain(&self, reference_index: &dyn ScalarIndex) -> bool {
        reference_index.results_are_row_addresses()
    }

    /// Optional single-file marker and default details for inferring metadata
    /// when legacy manifests omit `index_details`.
    fn legacy_index_file_marker(&self) -> Option<(&'static str, prost_types::Any)> {
        None
    }

    /// Load under a mapping whose payload may require asynchronous reads.
    ///
    /// This entry point is additive; the legacy [`load_index`](Self::load_index)
    /// path never routes through it.
    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if remapping.is_some() {
            debug_assert!(
                !self.supports_batch_row_id_remapping(),
                "{} advertises batch row-ID remapping but does not override load_index_with_remapping",
                self.name()
            );
            return Err(lance_core::Error::not_supported(format!(
                "{} does not support asynchronous row-ID remapping",
                self.name()
            )));
        }
        self.load_index(index_store, index_details, index_version, None, cache)
            .await
    }

    /// Whether this plugin stores its live handle under [`ScalarIndexCacheKey`]
    /// so callers may probe the warm cache before constructing a new
    /// [`LanceIndexStore`] when opening without batch remapping.
    ///
    /// Plugins that cache under a custom sized state key (such as BTree, Bitmap,
    /// NGram, LabelList, JSON, FM-Index) or that intentionally rebind per request
    /// (such as BloomFilter) must keep the default `false`.
    fn supports_live_cache_reuse(&self) -> bool {
        false
    }

    /// Look up a previously-opened index in the cache.
    ///
    /// `cache` is already per-index namespaced by the caller, so a plugin's key
    /// only needs to disambiguate entries within a single index.
    ///
    /// The default implementation reads an in-memory `Arc<dyn ScalarIndex>` entry.
    /// Plugins whose index has a serializable representation should override this
    /// (together with [`put_in_cache`](Self::put_in_cache)) to store that
    /// representation under a sized [`CacheKey`] with
    /// a codec, and reconstruct the index here. `index_store` and
    /// `frag_reuse_index` are provided so the override can rebuild the index
    /// without re-reading metadata.
    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        _frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(entry) = cache.get_unsized_with_key(&ScalarIndexCacheKey).await else {
            return Ok(None);
        };
        Ok(entry.index_for_store(&index_store, cache))
    }

    /// Store a freshly-opened index in the cache.
    ///
    /// `cache` is already per-index namespaced; see
    /// [`get_from_cache`](Self::get_from_cache).
    ///
    /// The default implementation stores the `Arc<dyn ScalarIndex>` in-memory.
    async fn put_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        cache
            .insert_unsized_with_key(
                &ScalarIndexCacheKey,
                Arc::new(StoreBoundScalarIndexCacheEntry::new(
                    index_store,
                    index,
                    cache,
                )),
            )
            .await;
        Ok(())
    }

    /// Provide cached state that owns no open readers or row-ID remappers.
    ///
    /// The cache keeps only a weak reference to the live index when this returns
    /// `Some`. The plugin must reconstruct a request's live index from the state
    /// in its open path. `None` preserves the default live-index cache.
    ///
    /// See [`single_flight_store_bound_open_with_snapshot`] for an example.
    fn cache_snapshot(&self, _index: &dyn ScalarIndex) -> Result<Option<Arc<dyn ScalarIndex>>> {
        Ok(None)
    }

    /// Reconstruct cached state with the current store and batch row-ID remapper.
    ///
    /// The caller scopes the state to an immutable index and fragment-reuse
    /// namespace. Implementations may share decoded and prewarmed data, but must
    /// replace request-owned readers and remappers. Returning `None` falls back
    /// to [`load_index_with_remapping`](Self::load_index_with_remapping).
    /// Plugins providing a [`cache_snapshot`](Self::cache_snapshot) for batch
    /// remapping should override this to preserve that state across requests.
    ///
    /// See [`single_flight_store_bound_open_with_snapshot`] for an example.
    fn rebind_with_remapping(
        &self,
        _index: &dyn ScalarIndex,
        _index_store: Arc<dyn IndexStore>,
        _remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        Ok(None)
    }

    /// Reconstruct cached state with the current store, batch row-ID remapper,
    /// and live request cache handle.
    ///
    /// Defaults to [`Self::rebind_with_remapping`]. Plugins whose cached state
    /// retains weak cache handles (such as FTS posting and document readers)
    /// override this to rebind those handles to `cache` across session turnover.
    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        _cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        self.rebind_with_remapping(index, index_store, remapping)
    }

    /// Open an index through the cache, awaiting `load` only on a miss.
    ///
    /// The default read-through / write-back over
    /// [`get_from_cache`](Self::get_from_cache) and
    /// [`put_in_cache`](Self::put_in_cache) does not coalesce concurrent cold
    /// opens; plugins with a serializable form should override with
    /// [`single_flight_open`] so one shared load populates the sized state key.
    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if let Some(index) = self
            .get_from_cache(index_store.clone(), frag_reuse_index, cache)
            .await?
        {
            return Ok(index);
        }
        let index = load.await?;
        self.put_in_cache(index_store, cache, index.clone()).await?;
        Ok(index)
    }

    /// Optional hook allowing a plugin to provide statistics without loading the index.
    async fn load_statistics(
        &self,
        _index_store: Arc<dyn IndexStore>,
        _index_details: &prost_types::Any,
    ) -> Result<Option<serde_json::Value>> {
        Ok(None)
    }

    /// Optional hook that plugins can use if they need to be aware of the registry
    fn attach_registry(&self, _registry: Arc<IndexPluginRegistry>) {}

    /// Validate that new segments can join the segments of the same logical
    /// index.
    ///
    /// Called before segments are committed next to `existing` segments (empty
    /// for a new index) and before segments are merged. Plugins whose segments
    /// are only compatible under identical parameters (for example shared hash
    /// functions) override this to reject drift; the default accepts any mix.
    fn validate_new_segments_against_existing(
        &self,
        _existing: &[&prost_types::Any],
        _incoming: &[&prost_types::Any],
    ) -> Result<()> {
        Ok(())
    }

    /// Returns a JSON string representation of the provided index details
    ///
    /// These details will be user-visible and should be considered part of the public
    /// API.  As a result, efforts should be made to ensure the information is backwards
    /// compatible and avoid breaking changes.
    fn details_as_json(&self, _details: &prost_types::Any) -> Result<serde_json::Value> {
        // Return an empty JSON object as the default implementation
        Ok(serde_json::json!({}))
    }

    /// Optionally create a seed writer for the given column.
    ///
    /// A seed writer observes column values during data file writes, accumulates
    /// compact statistics in memory, and serializes them as a global buffer
    /// embedded in the data file footer. The buffer is later harvested during
    /// index updates to skip a full column scan.
    ///
    /// All parameters needed to construct the writer must be derivable from
    /// `index_details` — this method must not perform any I/O. Return `Ok(None)`
    /// if this index type does not support seed writing.
    async fn create_seed_writer(
        &self,
        _field_path: &str,
        _data_type: &DataType,
        _index_details: &prost_types::Any,
    ) -> Result<Option<Box<dyn super::seed::IndexSeedWriter>>> {
        Ok(None)
    }

    /// Returns true if this index type may have seed buffers embedded in data
    /// files for the given index configuration.
    ///
    /// When false the caller can skip opening data files to look for seeds
    /// entirely, avoiding I/O for index types or configurations that never
    /// write seeds.
    fn might_use_seeds(&self, _index_details: &prost_types::Any) -> bool {
        false
    }

    /// Attempt to update `reference_index` using pre-harvested `seeds` instead
    /// of re-scanning column data.
    ///
    /// Each [`FragmentSeed`](super::seed::FragmentSeed) carries the raw bytes
    /// written by the corresponding [`IndexSeedWriter`](super::seed::IndexSeedWriter)
    /// and the original `metadata_value` stored in the data file, which the plugin
    /// can use for compatibility validation (e.g. confirming `rows_per_zone`).
    ///
    /// Return `Ok(Some(created))` if the seed-based update succeeded, or
    /// `Ok(None)` to signal that the caller should fall back to a full column scan.
    async fn update_from_seeds(
        &self,
        _seeds: Vec<super::seed::FragmentSeed>,
        _reference_index: Arc<dyn ScalarIndex>,
        _index_details: &prost_types::Any,
        _dest_store: &dyn IndexStore,
    ) -> Result<Option<CreatedIndex>> {
        Ok(None)
    }
}

/// A boxed, `Send` future performing the storage-level load of a scalar index
/// (compat checks, `load_index`, metrics).
///
/// Passed to [`ScalarIndexPlugin::get_or_insert_in_cache`], which awaits it at
/// most once on a cache miss and drops it un-awaited on a warm hit.
pub type ScalarIndexLoad<'a> = BoxFuture<'a, Result<Arc<dyn ScalarIndex>>>;

/// Single-flight open helper for plugins with a serializable form.
///
/// Concurrent cold opens of the same index coalesce onto one `load`: it runs
/// once, `to_state` converts the opened index to its sized state, and the state
/// is cached under `state_key` (persisted via the key's
/// [`CacheCodec`](lance_core::cache::CacheCodec)). Every caller — warm hits
/// included — then rebuilds the index from the shared state via `from_state`, an
/// IO-free reconstruct.
///
/// `to_state` / `from_state` mirror the plugin's
/// [`put_in_cache`](ScalarIndexPlugin::put_in_cache) /
/// [`get_from_cache`](ScalarIndexPlugin::get_from_cache), keeping the state
/// representation defined in one place.
pub async fn single_flight_open<K, ToState, FromState>(
    cache: &LanceCache,
    state_key: K,
    load: ScalarIndexLoad<'_>,
    to_state: ToState,
    from_state: FromState,
) -> Result<Arc<dyn ScalarIndex>>
where
    K: CacheKey + Send,
    K::ValueType: DeepSizeOf + Send + Sync + 'static,
    ToState: FnOnce(&dyn ScalarIndex) -> Result<K::ValueType> + Send,
    FromState: FnOnce(Arc<K::ValueType>) -> Result<Arc<dyn ScalarIndex>> + Send,
{
    let state = cache
        .get_or_insert_with_key(state_key, move || async move {
            let index = load.await?;
            to_state(index.as_ref())
        })
        .await?;
    from_state(state)
}

/// Coalesce index loading, rebinding cached state when supported by the caller.
pub async fn single_flight_store_bound_open<Rebind, RebindFuture>(
    index_store: Arc<dyn IndexStore>,
    cache: &LanceCache,
    load: ScalarIndexLoad<'_>,
    rebind: Rebind,
) -> Result<Arc<dyn ScalarIndex>>
where
    Rebind: FnOnce(Arc<dyn ScalarIndex>) -> RebindFuture + Send,
    RebindFuture: Future<Output = Result<Option<Arc<dyn ScalarIndex>>>> + Send,
{
    single_flight_store_bound_open_with_snapshot(index_store, cache, load, rebind, |_| Ok(None))
        .await
}

/// Retain a reader-free snapshot and only a weak reference to the live index
/// when the plugin supports it. Other indices keep their existing live cache.
///
/// If the state cannot be rebound, a new load supplies the request's readers.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_core::{cache::LanceCache, Result};
/// # use lance_index::scalar::{IndexStore, ScalarIndex};
/// # use lance_index::scalar::registry::{ScalarIndexLoad, ScalarIndexPlugin,
/// #     single_flight_store_bound_open_with_snapshot};
/// # use lance_index_core::remapping::BatchRowIdRemapper;
/// # async fn open(plugin: &dyn ScalarIndexPlugin, store: Arc<dyn IndexStore>,
/// #     cache: &LanceCache, load: ScalarIndexLoad<'_>,
/// #     remapping: Arc<dyn BatchRowIdRemapper>) -> Result<Arc<dyn ScalarIndex>> {
/// let rebind_store = store.clone();
/// single_flight_store_bound_open_with_snapshot(
///     store, cache, load,
///     |index| async move {
///         plugin.rebind_with_remapping(index.as_ref(), rebind_store, Some(remapping))
///     },
///     |index| plugin.cache_snapshot(index),
/// ).await
/// # }
/// ```
fn is_fts_scalar_index(index: &dyn ScalarIndex) -> bool {
    index
        .as_any()
        .downcast_ref::<crate::scalar::inverted::InvertedIndex>()
        .is_some()
}

pub async fn single_flight_store_bound_open_with_snapshot<Rebind, RebindFuture, Snapshot>(
    index_store: Arc<dyn IndexStore>,
    cache: &LanceCache,
    load: ScalarIndexLoad<'_>,
    rebind: Rebind,
    snapshot: Snapshot,
) -> Result<Arc<dyn ScalarIndex>>
where
    Rebind: FnOnce(Arc<dyn ScalarIndex>) -> RebindFuture + Send,
    RebindFuture: Future<Output = Result<Option<Arc<dyn ScalarIndex>>>> + Send,
    Snapshot: Fn(&dyn ScalarIndex) -> Result<Option<Arc<dyn ScalarIndex>>> + Send + Sync,
{
    let unverified_store =
        crate::scalar::lance_format::physical_store_identity(index_store.as_ref()).is_none();
    if unverified_store
        && let Some(entry) = cache.get_unsized_with_key(&ScalarIndexCacheKey).await
        && is_fts_scalar_index(entry.index().as_ref())
    {
        return load.await;
    }

    const UNVERIFIED_FTS_BYPASS_SENTINEL: &str = "__lance_internal_unverified_fts_cache_bypass__";

    let pending_load = Arc::new(Mutex::new(Some(load)));
    let loaded_index = Arc::new(OnceLock::new());
    let unverified_fts_bypass = Arc::new(OnceLock::new());
    let cache_handle = WeakLanceCache::from(cache);
    let cache_snapshot = &snapshot;
    let mut sentinel_retries = 0usize;
    let entry = loop {
        let cache_load = pending_load.clone();
        let cache_loaded_index = loaded_index.clone();
        let cache_unverified_fts_bypass = unverified_fts_bypass.clone();
        let cache_index_store = index_store.clone();
        let cache_handle_attempt = cache_handle.clone();
        match cache
            .get_or_insert_unsized_with_key(ScalarIndexCacheKey, move || async move {
                let load = take_scalar_index_load(&cache_load)?.ok_or_else(|| {
                    lance_core::Error::internal(
                        "store-bound scalar index cache loader was already consumed",
                    )
                })?;
                let index = load.await?;
                if unverified_store && is_fts_scalar_index(index.as_ref()) {
                    // Keep non-FTS single-flight coalescing intact while guaranteeing
                    // an unverified FTS index is never inserted into `ScalarIndexCacheKey`.
                    let _ = cache_unverified_fts_bypass.set(index);
                    return Err(lance_core::Error::internal(UNVERIFIED_FTS_BYPASS_SENTINEL));
                }
                cache_loaded_index.get_or_init(|| index.clone());
                let snapshot = cache_snapshot(index.as_ref())?;
                Ok(Arc::new(
                    StoreBoundScalarIndexCacheEntry::with_snapshot_handle(
                        cache_index_store,
                        index,
                        snapshot,
                        cache_handle_attempt,
                    ),
                ))
            })
            .await
        {
            Ok(entry) => {
                if unverified_store
                    && is_fts_scalar_index(entry.index().as_ref())
                    && let Some(load) = take_scalar_index_load(&pending_load)?
                {
                    return load.await;
                }
                break entry;
            }
            Err(err) if unverified_store => {
                if let Some(index) = unverified_fts_bypass.get() {
                    return Ok(index.clone());
                }
                if err.to_string().contains(UNVERIFIED_FTS_BYPASS_SENTINEL)
                    && let Some(load) = take_scalar_index_load(&pending_load)?
                {
                    return load.await;
                }
                return Err(err);
            }
            Err(err) if err.to_string().contains(UNVERIFIED_FTS_BYPASS_SENTINEL) => {
                // Under coalescing backends (such as Moka), an unverified FTS
                // leader returns the bypass sentinel to avoid publishing an
                // unverified FTS entry, and the backend propagates that error
                // to concurrent verified waiters. Retry through the cache while
                // our loader is still unconsumed so verified callers still
                // coalesce and populate `ScalarIndexCacheKey` cleanly; after a
                // bounded number of retries, load directly and publish.
                let has_pending_load = pending_load
                    .lock()
                    .map_err(|_| {
                        lance_core::Error::internal(
                            "store-bound scalar index cache loader lock was poisoned",
                        )
                    })?
                    .is_some();
                if !has_pending_load {
                    return Err(err);
                }
                if sentinel_retries < 4 {
                    sentinel_retries += 1;
                    continue;
                }
                let load = take_scalar_index_load(&pending_load)?.ok_or_else(|| {
                    lance_core::Error::internal(
                        "store-bound scalar index cache loader was already consumed",
                    )
                })?;
                let index = load.await?;
                let snapshot = cache_snapshot(index.as_ref())?;
                let entry = Arc::new(StoreBoundScalarIndexCacheEntry::with_snapshot_handle(
                    index_store,
                    index.clone(),
                    snapshot,
                    cache_handle,
                ));
                cache
                    .insert_unsized_with_key(&ScalarIndexCacheKey, entry)
                    .await;
                return Ok(index);
            }
            Err(err) => return Err(err),
        }
    };

    // Another request can replace the shared slot after our load is published
    // but before this caller resumes. Keep the result of our own load so that
    // this request always receives the storage binding it opened.
    if let Some(index) = loaded_index.get() {
        return Ok(index.clone());
    }

    let binding = entry.binding.load_full();
    if binding
        .index_store
        .upgrade()
        .is_some_and(|cached_store| index_store.is_same_storage_binding(cached_store.as_ref()))
        && binding.cache_handle.same_handle(cache)
        && let Some(index) = binding.live_index()
    {
        return Ok(index);
    }

    // Reader-free state can be rebound independently for each request. Do not
    // let a slow or cancelled binding delay unrelated requests. Publish only
    // if the source binding is still current, so a delayed caller cannot roll
    // the cache back after another request has replaced it.
    if let Some(index) = rebind(binding.index.clone()).await? {
        let snapshot = snapshot(index.as_ref())?;
        let previous = entry.binding.compare_and_swap(
            &binding,
            Arc::new(StoreBoundScalarIndexBinding::new(
                index_store.clone(),
                index.clone(),
                snapshot,
                WeakLanceCache::from(cache),
            )),
        );
        if !Arc::ptr_eq(&previous, &binding)
            && previous.index_store.upgrade().is_some_and(|cached_store| {
                index_store.is_same_storage_binding(cached_store.as_ref())
            })
            && previous.cache_handle.same_handle(cache)
            && let Some(index) = previous.live_index()
        {
            return Ok(index);
        }
        return Ok(index);
    }

    // The cache slot stays stable across rotations. Serialize replacements and
    // recheck after locking so same-binding waiters reuse the first reload.
    let _replacement_guard = entry.replacement_guard.lock().await;
    if let Some(index) = entry.index_for_store(&index_store, cache) {
        return Ok(index);
    }

    let load = take_scalar_index_load(&pending_load)?.ok_or_else(|| {
        lance_core::Error::internal("store-bound scalar index load has no retained result")
    })?;
    let index = load.await?;
    let snapshot = snapshot(index.as_ref())?;
    entry
        .binding
        .store(Arc::new(StoreBoundScalarIndexBinding::new(
            index_store,
            index.clone(),
            snapshot,
            WeakLanceCache::from(cache),
        )));
    Ok(index)
}

fn take_scalar_index_load<'a>(
    pending_load: &Arc<Mutex<Option<ScalarIndexLoad<'a>>>>,
) -> Result<Option<ScalarIndexLoad<'a>>> {
    pending_load
        .lock()
        .map_err(|_| {
            lance_core::Error::internal("store-bound scalar index cache loader mutex was poisoned")
        })
        .map(|mut pending_load| pending_load.take())
}

enum BindingStore {
    Strong(Arc<dyn IndexStore>),
    Weak(Weak<dyn IndexStore>),
}

impl BindingStore {
    fn upgrade(&self) -> Option<Arc<dyn IndexStore>> {
        match self {
            Self::Strong(store) => Some(store.clone()),
            Self::Weak(store) => store.upgrade(),
        }
    }
}

impl DeepSizeOf for BindingStore {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        match self {
            Self::Strong(store) => store.deep_size_of_children(context),
            Self::Weak(_) => 0,
        }
    }
}

/// Cached scalar state together with the store binding used to open it.
struct StoreBoundScalarIndexBinding {
    index_store: BindingStore,
    index: Arc<dyn ScalarIndex>,
    // With a snapshot, active requests may share a live reader, but the cache
    // must not extend that reader's lifetime. None preserves live-only plugins.
    live_index: Option<Weak<dyn ScalarIndex>>,
    // The cache wrapper handle used when this binding was constructed so two
    // live sessions sharing a backend and storage never cross-reuse handles.
    cache_handle: WeakLanceCache,
}

impl DeepSizeOf for StoreBoundScalarIndexBinding {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.index_store.deep_size_of_children(context) + self.index.deep_size_of_children(context)
    }
}

impl StoreBoundScalarIndexBinding {
    fn new(
        index_store: Arc<dyn IndexStore>,
        index: Arc<dyn ScalarIndex>,
        snapshot: Option<Arc<dyn ScalarIndex>>,
        cache_handle: WeakLanceCache,
    ) -> Self {
        let (index_store, index, live_index) = match snapshot {
            Some(snapshot) => (
                BindingStore::Weak(Arc::downgrade(&index_store)),
                snapshot,
                Some(Arc::downgrade(&index)),
            ),
            None => (BindingStore::Strong(index_store), index, None),
        };
        Self {
            index_store,
            index,
            live_index,
            cache_handle,
        }
    }

    fn live_index(&self) -> Option<Arc<dyn ScalarIndex>> {
        match &self.live_index {
            Some(index) => index.upgrade(),
            None => Some(self.index.clone()),
        }
    }
}

/// A stable cache slot for a scalar index's state and current storage binding.
pub struct StoreBoundScalarIndexCacheEntry {
    binding: ArcSwap<StoreBoundScalarIndexBinding>,
    replacement_guard: tokio::sync::Mutex<()>,
}

impl DeepSizeOf for StoreBoundScalarIndexCacheEntry {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.binding.load_full().deep_size_of_children(context)
    }
}

impl StoreBoundScalarIndexCacheEntry {
    fn new(
        index_store: Arc<dyn IndexStore>,
        index: Arc<dyn ScalarIndex>,
        cache: &LanceCache,
    ) -> Self {
        Self::with_snapshot(index_store, index, None, cache)
    }

    pub(crate) fn with_snapshot(
        index_store: Arc<dyn IndexStore>,
        index: Arc<dyn ScalarIndex>,
        snapshot: Option<Arc<dyn ScalarIndex>>,
        cache: &LanceCache,
    ) -> Self {
        Self::with_snapshot_handle(index_store, index, snapshot, WeakLanceCache::from(cache))
    }

    fn with_snapshot_handle(
        index_store: Arc<dyn IndexStore>,
        index: Arc<dyn ScalarIndex>,
        snapshot: Option<Arc<dyn ScalarIndex>>,
        cache_handle: WeakLanceCache,
    ) -> Self {
        Self {
            binding: ArcSwap::from_pointee(StoreBoundScalarIndexBinding::new(
                index_store,
                index,
                snapshot,
                cache_handle,
            )),
            replacement_guard: tokio::sync::Mutex::new(()),
        }
    }

    pub(crate) fn index_for_store(
        &self,
        index_store: &Arc<dyn IndexStore>,
        cache: &LanceCache,
    ) -> Option<Arc<dyn ScalarIndex>> {
        let binding = self.binding.load();
        (binding
            .index_store
            .upgrade()
            .is_some_and(|cached_store| index_store.is_same_storage_binding(cached_store.as_ref()))
            && binding.cache_handle.same_handle(cache))
        .then(|| binding.live_index())
        .flatten()
    }

    /// Return whether this cache entry currently holds a live index handle.
    ///
    /// Callers can use this cheap check before resolving storage paths so
    /// snapshot-only entries whose live handle has dropped fall through without
    /// extra allocations.
    pub fn has_live_index(&self) -> bool {
        let binding = self.binding.load();
        binding
            .live_index
            .as_ref()
            .is_none_or(|weak| weak.strong_count() > 0)
    }

    /// Reuse the cached live index if it is already bound to a default
    /// [`LanceIndexStore`] matching `(storage, index_dir, metadata_cache,
    /// format_version)` and the caller's exact `cache` handle.
    pub fn live_index_for_lance_store(
        &self,
        storage: &Arc<Storage>,
        index_dir: &Path,
        metadata_cache: &LanceCache,
        format_version: ConcreteFileVersion,
        cache: &LanceCache,
    ) -> Option<Arc<dyn ScalarIndex>> {
        let binding = self.binding.load();
        if !binding.cache_handle.same_handle(cache) {
            return None;
        }
        let cached_store_arc = binding.index_store.upgrade()?;
        let cached_store = cached_store_arc
            .as_any()
            .downcast_ref::<LanceIndexStore>()?;
        if !cached_store.matches_warm_cache_binding(
            storage,
            index_dir,
            metadata_cache,
            format_version,
        ) {
            return None;
        }
        binding.live_index()
    }

    /// Return the live index, or its reader-free snapshot after the request ends.
    pub fn index(&self) -> Arc<dyn ScalarIndex> {
        let binding = self.binding.load();
        binding
            .live_index()
            .unwrap_or_else(|| binding.index.clone())
    }
}

/// In-memory cache key for a scalar index's storage-bound state.
///
/// Used by the default [`ScalarIndexPlugin::get_from_cache`] /
/// [`ScalarIndexPlugin::put_in_cache`] implementations. The cache is already
/// per-index namespaced by the caller, so a constant key suffices. The entry
/// cannot be serialized, so this is an [`UnsizedCacheKey`] with no codec —
/// plugins that want a persistable cache entry override those methods with a
/// sized key.
pub struct ScalarIndexCacheKey;

impl UnsizedCacheKey for ScalarIndexCacheKey {
    type ValueType = StoreBoundScalarIndexCacheEntry;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed("scalar_index")
    }

    fn type_name() -> &'static str {
        "ScalarIndex"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.registry.scalar-index-key", 2)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, pin::Pin};

    use arrow_schema::Schema;
    use futures::FutureExt;
    use lance_core::cache::{
        CacheBackend, CacheCodec, CacheEntry, InternalCacheKey, MokaCacheBackend,
    };
    use lance_io::storage::Storage;
    use tokio::sync::Notify;

    use crate::scalar::inverted::{
        InvertedIndex, InvertedIndexParams, METADATA_FILE, TOKEN_SET_FORMAT_KEY, TokenSetFormat,
    };
    use crate::scalar::lance_format::LanceIndexStore;

    #[test]
    fn test_plugin_defaults_to_no_additional_field_ids() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let details =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();
        assert!(
            registry
                .get_plugin_by_details(&details)
                .unwrap()
                .additional_field_ids(&details)
                .unwrap()
                .is_empty()
        );
    }

    /// Pause the cold caller after publication, allowing a warm caller to rotate
    /// the same entry before the cold caller receives its result.
    #[derive(Debug)]
    struct PauseColdReturn {
        inner: MokaCacheBackend,
        published: Notify,
        resume: Notify,
    }

    #[async_trait]
    impl CacheBackend for PauseColdReturn {
        async fn get(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            self.inner.get(key, codec).await
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            codec: Option<CacheCodec>,
        ) {
            self.inner.insert(key, entry, size_bytes, codec).await;
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: Pin<Box<dyn Future<Output = Result<(CacheEntry, usize)>> + Send + 'a>>,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            let result = self.inner.get_or_insert(key, loader, codec).await?;
            if !result.1 {
                self.published.notify_one();
                self.resume.notified().await;
            }
            Ok(result)
        }

        async fn invalidate(&self, key: &InternalCacheKey) {
            self.inner.invalidate(key).await;
        }

        async fn clear(&self) {
            self.inner.clear().await;
        }

        async fn num_entries(&self) -> usize {
            self.inner.num_entries().await
        }

        async fn size_bytes(&self) -> usize {
            self.inner.size_bytes().await
        }
    }

    async fn empty_index_bindings() -> [(Arc<dyn IndexStore>, Arc<dyn ScalarIndex>); 2] {
        let storage = Storage::memory();
        let metadata_cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        let store_a: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage.clone()),
            "index".into(),
            metadata_cache.clone(),
        ));
        let store_b: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            "index".into(),
            metadata_cache,
        ));
        assert!(!store_a.is_same_storage_binding(store_b.as_ref()));
        let mut writer = store_a
            .new_index_file(METADATA_FILE, Arc::new(Schema::empty()))
            .await
            .unwrap();
        writer
            .finish_with_metadata(HashMap::from([
                ("partitions".to_owned(), "[]".to_owned()),
                (
                    "params".to_owned(),
                    serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
                ),
                (
                    TOKEN_SET_FORMAT_KEY.to_owned(),
                    TokenSetFormat::default().to_string(),
                ),
            ]))
            .await
            .unwrap();
        let index_cache = LanceCache::no_cache();
        let index_a = InvertedIndex::load(store_a.clone(), None, &index_cache)
            .await
            .unwrap();
        let index_b = InvertedIndex::load(store_b.clone(), None, &index_cache)
            .await
            .unwrap();
        [(store_a, index_a), (store_b, index_b)]
    }

    #[tokio::test]
    async fn test_cold_scalar_open_keeps_its_binding_after_concurrent_rotation() {
        let [(store_a, index_a), (store_b, index_b)] = empty_index_bindings().await;
        let backend = Arc::new(PauseColdReturn {
            inner: MokaCacheBackend::with_capacity(1024 * 1024),
            published: Notify::new(),
            resume: Notify::new(),
        });
        let cache = LanceCache::with_backend(backend.clone());
        let cold_cache = cache.clone();
        let cold_index = index_a.clone();
        let cold = tokio::spawn(async move {
            single_flight_store_bound_open(
                store_a,
                &cold_cache,
                async move { Ok(cold_index) }.boxed(),
                |_| async { panic!("cold caller must keep its own loaded index") },
            )
            .await
        });
        backend.published.notified().await;
        let replacement = index_b.clone();
        let warm = single_flight_store_bound_open(
            store_b,
            &cache,
            async { panic!("warm caller must rebind the cached index") }.boxed(),
            |_| async move { Ok(Some(replacement)) },
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&warm, &index_b));
        backend.resume.notify_one();
        let cold = cold.await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&cold, &index_a));
        let cached = cache
            .get_unsized_with_key(&ScalarIndexCacheKey)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&cached.index(), &index_b));
    }

    #[tokio::test]
    async fn test_independent_scalar_rebinds_do_not_wait_for_each_other() {
        let [(store_a, index_a), (store_b, index_b)] = empty_index_bindings().await;
        let [(store_c, index_c), _] = empty_index_bindings().await;
        let cache = LanceCache::with_capacity(1024 * 1024);
        let entry = Arc::new(StoreBoundScalarIndexCacheEntry::new(
            store_a, index_a, &cache,
        ));
        cache
            .insert_unsized_with_key(&ScalarIndexCacheKey, entry.clone())
            .await;
        let started = Arc::new(Notify::new());
        let resume = Arc::new(Notify::new());
        let slow_started = started.clone();
        let slow_resume = resume.clone();
        let slow_cache = cache.clone();
        let slow_index = index_b.clone();
        let slow = tokio::spawn(async move {
            single_flight_store_bound_open(
                store_b,
                &slow_cache,
                async { panic!("warm request must not reload metadata") }.boxed(),
                |_| async move {
                    slow_started.notify_one();
                    slow_resume.notified().await;
                    Ok(Some(slow_index))
                },
            )
            .await
        });
        started.notified().await;
        let fast_index = index_c.clone();
        let fast = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            single_flight_store_bound_open(
                store_c,
                &cache,
                async { panic!("warm request must not reload metadata") }.boxed(),
                |_| async move { Ok(Some(fast_index)) },
            ),
        )
        .await;
        resume.notify_one();
        let slow = slow.await.unwrap().unwrap();
        let fast = fast
            .expect("an independent request waited for another binding's rebind")
            .unwrap();
        assert!(Arc::ptr_eq(&slow, &index_b));
        assert!(Arc::ptr_eq(&fast, &index_c));
        assert!(
            Arc::ptr_eq(&entry.index(), &index_c),
            "a delayed rebind must not overwrite the newer cache binding"
        );
    }

    #[tokio::test]
    async fn test_failed_or_cancelled_scalar_rebind_preserves_cached_binding() {
        let [(store_a, index_a), (store_b, index_b)] = empty_index_bindings().await;
        let cache = LanceCache::with_capacity(1024 * 1024);
        let entry = Arc::new(StoreBoundScalarIndexCacheEntry::new(
            store_a,
            index_a.clone(),
            &cache,
        ));
        cache
            .insert_unsized_with_key(&ScalarIndexCacheKey, entry.clone())
            .await;
        let error = single_flight_store_bound_open(
            store_b.clone(),
            &cache,
            async { panic!("failed rebind must not fall back to loading") }.boxed(),
            |_| async { Err(lance_core::Error::io("replacement credentials revoked")) },
        )
        .await
        .unwrap_err();
        assert!(matches!(error, lance_core::Error::IO { .. }));
        assert!(
            error
                .to_string()
                .contains("replacement credentials revoked")
        );
        assert!(Arc::ptr_eq(&entry.index(), &index_a));

        let started = Arc::new(Notify::new());
        let cancel_started = started.clone();
        let cancel_cache = cache.clone();
        let cancel_store = store_b.clone();
        let cancelled = tokio::spawn(async move {
            single_flight_store_bound_open(
                cancel_store,
                &cancel_cache,
                async { panic!("cancelled rebind must not fall back to loading") }.boxed(),
                |_| async move {
                    cancel_started.notify_one();
                    futures::future::pending().await
                },
            )
            .await
        });
        started.notified().await;
        cancelled.abort();
        assert!(cancelled.await.unwrap_err().is_cancelled());
        assert!(Arc::ptr_eq(&entry.index(), &index_a));

        let replacement = index_b.clone();
        let reopened = single_flight_store_bound_open(
            store_b,
            &cache,
            async { panic!("retry must rebind the cached index") }.boxed(),
            |_| async move { Ok(Some(replacement)) },
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&reopened, &index_b));
        assert!(Arc::ptr_eq(&entry.index(), &index_b));
    }

    #[tokio::test]
    async fn test_downcast_scalar_index_preserves_arc_identity_and_weak_release() {
        let storage = Arc::new(Storage::memory());
        let index_dir = Path::from("downcast-identity-test");
        let metadata_cache = LanceCache::with_capacity(1024 * 1024);
        let format_version = ConcreteFileVersion::V2_0;
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            index_dir.clone(),
            Arc::new(metadata_cache.with_key_prefix(index_dir.as_ref())),
            format_version,
        ));
        let mut metadata = HashMap::new();
        metadata.insert(
            "params".to_string(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        );
        metadata.insert("partitions".to_string(), "[]".to_string());
        metadata.insert(
            TOKEN_SET_FORMAT_KEY.to_string(),
            TokenSetFormat::Fst.to_string(),
        );
        let schema = Arc::new(Schema::new_with_metadata(Fields::empty(), metadata));
        let mut writer = store.new_index_file(METADATA_FILE, schema).await.unwrap();
        writer.finish().await.unwrap();

        let cache = LanceCache::with_capacity(1024 * 1024);
        let load_store = store.clone();
        let load_cache = cache.clone();
        let opened = single_flight_store_bound_open_with_snapshot(
            store.clone(),
            &cache,
            async move {
                Ok(InvertedIndex::load(load_store, None, &load_cache).await?
                    as Arc<dyn ScalarIndex>)
            }
            .boxed(),
            |_| async { panic!("same live handle must be reused without rebind") },
            |index| crate::scalar::inverted::InvertedIndexPlugin.cache_snapshot(index),
        )
        .await
        .unwrap();

        // Wrong concrete type returns Err with the exact original Arc preserved.
        let wrong_ptr = Arc::as_ptr(&opened) as *const () as usize;
        let returned =
            crate::scalar::downcast_scalar_index::<crate::scalar::zonemap::ZoneMapIndex>(opened)
                .expect_err("InvertedIndex must not downcast to ZoneMapIndex");
        assert_eq!(Arc::as_ptr(&returned) as *const () as usize, wrong_ptr);

        // Correct concrete type preserves the exact ArcInner allocation so the
        // cache's Weak<dyn ScalarIndex> stays alive for the query lifetime.
        let inverted = crate::scalar::downcast_scalar_index::<InvertedIndex>(returned)
            .expect("InvertedIndex downcast must succeed");
        assert_eq!(Arc::as_ptr(&inverted) as *const () as usize, wrong_ptr);

        let entry = cache
            .get_unsized_with_key(&ScalarIndexCacheKey)
            .await
            .expect("entry must be cached");
        let warm = entry
            .live_index_for_lance_store(
                &storage,
                &index_dir,
                &metadata_cache,
                format_version,
                &cache,
            )
            .expect(
                "live_index weak ref must stay alive while downcast Arc<InvertedIndex> is held",
            );
        assert_eq!(Arc::as_ptr(&warm) as *const () as usize, wrong_ptr);

        // Dropping all live handles releases the weak reference immediately (#9937).
        drop(warm);
        drop(inverted);
        assert!(
            entry
                .live_index_for_lance_store(
                    &storage,
                    &index_dir,
                    &metadata_cache,
                    format_version,
                    &cache,
                )
                .is_none(),
            "dropping all live Arc<InvertedIndex> handles must release live_index weak ref"
        );
    }

    #[tokio::test]
    async fn test_store_bound_entry_cache_handle_isolation() {
        let storage = Arc::new(Storage::memory());
        let index_dir = Path::from("two-session-isolation-test");
        let metadata_cache = LanceCache::with_capacity(1024 * 1024);
        let format_version = ConcreteFileVersion::V2_0;
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::with_format_version(
            storage.clone(),
            index_dir.clone(),
            Arc::new(metadata_cache.with_key_prefix(index_dir.as_ref())),
            format_version,
        ));
        let mut metadata = HashMap::new();
        metadata.insert(
            "params".to_string(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        );
        metadata.insert("partitions".to_string(), "[]".to_string());
        metadata.insert(
            TOKEN_SET_FORMAT_KEY.to_string(),
            TokenSetFormat::Fst.to_string(),
        );
        let schema = Arc::new(Schema::new_with_metadata(Fields::empty(), metadata));
        let mut writer = store.new_index_file(METADATA_FILE, schema).await.unwrap();
        writer.finish().await.unwrap();

        let shared_backend = Arc::new(MokaCacheBackend::with_capacity(1024 * 1024));
        let cache_a = LanceCache::with_backend(shared_backend.clone()).with_key_prefix("seg-1");
        let cache_b = LanceCache::with_backend(shared_backend).with_key_prefix("seg-1");

        let index_a: Arc<dyn ScalarIndex> = InvertedIndex::load(store.clone(), None, &cache_a)
            .await
            .unwrap();
        let entry = Arc::new(StoreBoundScalarIndexCacheEntry::new(
            store.clone(),
            index_a.clone(),
            &cache_a,
        ));
        cache_a
            .insert_unsized_with_key(&ScalarIndexCacheKey, entry.clone())
            .await;

        assert!(
            entry
                .live_index_for_lance_store(
                    &storage,
                    &index_dir,
                    &metadata_cache,
                    format_version,
                    &cache_a,
                )
                .is_some()
        );
        assert!(
            entry
                .live_index_for_lance_store(
                    &storage,
                    &index_dir,
                    &metadata_cache,
                    format_version,
                    &cache_b,
                )
                .is_none(),
            "a second live LanceCache wrapper sharing the same backend must not reuse Session A's live handle"
        );
        assert!(
            entry.index_for_store(&store, &cache_b).is_none(),
            "index_for_store must enforce exact cache_handle identity across live sessions"
        );
    }

    #[tokio::test]
    async fn test_unverified_store_preserves_non_fts_single_flight() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct DefaultUnverifiedWrapper;
        impl lance_io::storage::BackendWrapper for DefaultUnverifiedWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn lance_io::storage::StorageBackend>,
            ) -> Arc<dyn lance_io::storage::StorageBackend> {
                original
            }
        }

        #[derive(Debug)]
        struct DummyNonFtsIndex;
        impl DeepSizeOf for DummyNonFtsIndex {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                0
            }
        }
        #[async_trait::async_trait]
        impl crate::Index for DummyNonFtsIndex {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_index(self: Arc<Self>) -> Arc<dyn crate::Index> {
                self
            }
            fn statistics(&self) -> Result<serde_json::Value> {
                Ok(serde_json::json!({}))
            }
            async fn prewarm(&self) -> Result<()> {
                Ok(())
            }
            fn index_type(&self) -> crate::IndexType {
                crate::IndexType::Bitmap
            }
            async fn calculate_included_frags(&self) -> Result<roaring::RoaringBitmap> {
                Ok(roaring::RoaringBitmap::new())
            }
        }
        #[async_trait::async_trait]
        impl ScalarIndex for DummyNonFtsIndex {
            async fn search(
                &self,
                _query: &dyn crate::scalar::AnyQuery,
                _metrics: &dyn crate::metrics::MetricsCollector,
            ) -> Result<crate::scalar::SearchResult> {
                unimplemented!()
            }
            async fn remap(
                &self,
                _mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
                _dest_store: &dyn IndexStore,
            ) -> Result<crate::scalar::CreatedIndex> {
                unimplemented!()
            }
            async fn update(
                &self,
                _new_data: datafusion_execution::SendableRecordBatchStream,
                _dest_store: &dyn IndexStore,
                _old_data_filter: Option<crate::scalar::OldIndexDataFilter>,
            ) -> Result<crate::scalar::CreatedIndex> {
                unimplemented!()
            }
            fn update_criteria(&self) -> crate::scalar::UpdateCriteria {
                unimplemented!()
            }
            fn derive_index_params(&self) -> Result<crate::scalar::ScalarIndexParams> {
                unimplemented!()
            }
        }

        let mut storage = Storage::memory();
        storage.apply_wrapper(&DefaultUnverifiedWrapper);
        assert!(storage.physical_store_id().is_none());
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(storage),
            lance_io::storage::Path::from("non_fts_single_flight"),
            Arc::new(LanceCache::no_cache()),
        ));
        let non_fts: Arc<dyn ScalarIndex> = Arc::new(DummyNonFtsIndex);

        let cache = LanceCache::with_capacity(1024 * 1024);
        let load_calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());

        let c1 = cache.clone();
        let s1 = store.clone();
        let idx1 = non_fts.clone();
        let calls1 = load_calls.clone();
        let started1 = started.clone();
        let release1 = release.clone();
        let leader = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s1,
                &c1,
                async move {
                    calls1.fetch_add(1, Ordering::SeqCst);
                    started1.notify_one();
                    release1.notified().await;
                    Ok(idx1)
                }
                .boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        started.notified().await;
        let c2 = cache.clone();
        let s2 = store.clone();
        let idx2 = non_fts.clone();
        let calls2 = load_calls.clone();
        let waiter = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s2,
                &c2,
                async move {
                    calls2.fetch_add(1, Ordering::SeqCst);
                    Ok(idx2)
                }
                .boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        tokio::task::yield_now().await;
        release.notify_one();

        let r1 = leader.await.unwrap().unwrap();
        let r2 = waiter.await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&r1, &non_fts));
        assert!(Arc::ptr_eq(&r2, &non_fts));
        assert_eq!(
            load_calls.load(Ordering::SeqCst),
            1,
            "concurrent non-FTS opens on an unverified store must coalesce via single-flight"
        );
    }

    #[tokio::test]
    async fn test_moka_mixed_binding_unverified_leader_verified_waiter_fts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct DefaultUnverifiedWrapper;
        impl lance_io::storage::BackendWrapper for DefaultUnverifiedWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn lance_io::storage::StorageBackend>,
            ) -> Arc<dyn lance_io::storage::StorageBackend> {
                original
            }
        }

        #[derive(Debug)]
        struct DummyFtsIndex {
            tag: &'static str,
        }
        impl DeepSizeOf for DummyFtsIndex {
            fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
                0
            }
        }
        #[async_trait::async_trait]
        impl crate::Index for DummyFtsIndex {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_index(self: Arc<Self>) -> Arc<dyn crate::Index> {
                self
            }
            fn statistics(&self) -> Result<serde_json::Value> {
                Ok(serde_json::json!({ "tag": self.tag }))
            }
            async fn prewarm(&self) -> Result<()> {
                Ok(())
            }
            fn index_type(&self) -> crate::IndexType {
                crate::IndexType::Inverted
            }
            async fn calculate_included_frags(&self) -> Result<roaring::RoaringBitmap> {
                Ok(roaring::RoaringBitmap::new())
            }
        }
        #[async_trait::async_trait]
        impl ScalarIndex for DummyFtsIndex {
            async fn search(
                &self,
                _query: &dyn crate::scalar::AnyQuery,
                _metrics: &dyn crate::metrics::MetricsCollector,
            ) -> Result<crate::scalar::SearchResult> {
                unimplemented!()
            }
            async fn remap(
                &self,
                _mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
                _dest_store: &dyn IndexStore,
            ) -> Result<crate::scalar::CreatedIndex> {
                unimplemented!()
            }
            async fn update(
                &self,
                _new_data: datafusion_execution::SendableRecordBatchStream,
                _dest_store: &dyn IndexStore,
                _old_data_filter: Option<crate::scalar::OldIndexDataFilter>,
            ) -> Result<crate::scalar::CreatedIndex> {
                unimplemented!()
            }
            fn update_criteria(&self) -> crate::scalar::UpdateCriteria {
                unimplemented!()
            }
            fn derive_index_params(&self) -> Result<crate::scalar::ScalarIndexParams> {
                unimplemented!()
            }
        }

        let dir = lance_core::utils::tempfile::TempObjDir::default();
        let verified_storage = Arc::new(Storage::local());
        assert!(verified_storage.physical_store_id().is_some());
        let verified_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            verified_storage,
            (*dir).clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let mut unverified_storage = Storage::local();
        unverified_storage.apply_wrapper(&DefaultUnverifiedWrapper);
        assert!(unverified_storage.physical_store_id().is_none());
        let unverified_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(unverified_storage),
            (*dir).clone(),
            Arc::new(LanceCache::no_cache()),
        ));

        let cache = LanceCache::with_backend(Arc::new(
            lance_core::cache::MokaCacheBackend::with_capacity(8 * 1024 * 1024),
        ));

        let unverified_idx: Arc<dyn ScalarIndex> = Arc::new(DummyFtsIndex { tag: "unverified" });
        let verified_idx: Arc<dyn ScalarIndex> = Arc::new(DummyFtsIndex { tag: "verified" });
        let unverified_loads = Arc::new(AtomicUsize::new(0));
        let verified_loads = Arc::new(AtomicUsize::new(0));
        let leader_started = Arc::new(Notify::new());
        let release_leader = Arc::new(Notify::new());

        // Case 1: Unverified caller leads a cold FTS load while a verified caller
        // waits on the same Moka `ScalarIndexCacheKey`. Moka shares the leader's
        // internal bypass sentinel error with waiters; the verified waiter must
        // recover cleanly, run its own load, and populate `ScalarIndexCacheKey`.
        let c1 = cache.clone();
        let s1 = unverified_store.clone();
        let idx1 = unverified_idx.clone();
        let l1 = unverified_loads.clone();
        let started1 = leader_started.clone();
        let release1 = release_leader.clone();
        let leader = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s1,
                &c1,
                async move {
                    l1.fetch_add(1, Ordering::SeqCst);
                    started1.notify_one();
                    release1.notified().await;
                    Ok(idx1)
                }
                .boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        leader_started.notified().await;

        let c2 = cache.clone();
        let s2 = verified_store.clone();
        let idx2 = verified_idx.clone();
        let l2 = verified_loads.clone();
        let waiter = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s2,
                &c2,
                async move {
                    l2.fetch_add(1, Ordering::SeqCst);
                    Ok(idx2)
                }
                .boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        // Give the verified waiter a moment to enter Moka's in-flight coalescing map.
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        release_leader.notify_one();

        let r_leader = leader.await.unwrap().unwrap();
        let r_waiter = waiter.await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&r_leader, &unverified_idx));
        assert!(Arc::ptr_eq(&r_waiter, &verified_idx));
        assert_eq!(unverified_loads.load(Ordering::SeqCst), 1);
        assert_eq!(verified_loads.load(Ordering::SeqCst), 1);

        // Cache must now hold the verified entry; a subsequent verified caller
        // hits the cache with 0 loads, while an unverified caller still bypasses.
        let r_hit = single_flight_store_bound_open_with_snapshot(
            verified_store.clone(),
            &cache,
            async move {
                panic!("subsequent verified caller must hit ScalarIndexCacheKey");
            }
            .boxed(),
            |_| async { Ok(None) },
            |_| Ok(None),
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&r_hit, &verified_idx));

        let unverified_after = single_flight_store_bound_open_with_snapshot(
            unverified_store.clone(),
            &cache,
            {
                let idx = unverified_idx.clone();
                let loads = unverified_loads.clone();
                async move {
                    loads.fetch_add(1, Ordering::SeqCst);
                    Ok(idx)
                }
                .boxed()
            },
            |_| async { Ok(None) },
            |_| Ok(None),
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&unverified_after, &unverified_idx));
        assert_eq!(unverified_loads.load(Ordering::SeqCst), 2);

        // Case 2: Verified caller leads while an unverified caller waits on a
        // fresh Moka cache -> verified caches, unverified bypasses and loads its own.
        let cache2 = LanceCache::with_backend(Arc::new(
            lance_core::cache::MokaCacheBackend::with_capacity(8 * 1024 * 1024),
        ));
        let started2 = Arc::new(Notify::new());
        let release2 = Arc::new(Notify::new());
        let c_v = cache2.clone();
        let s_v = verified_store.clone();
        let idx_v = verified_idx.clone();
        let st_v = started2.clone();
        let rel_v = release2.clone();
        let v_leader = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s_v,
                &c_v,
                async move {
                    st_v.notify_one();
                    rel_v.notified().await;
                    Ok(idx_v)
                }
                .boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        started2.notified().await;
        let c_u = cache2.clone();
        let s_u = unverified_store.clone();
        let idx_u = unverified_idx.clone();
        let u_waiter = tokio::spawn(async move {
            single_flight_store_bound_open_with_snapshot(
                s_u,
                &c_u,
                async move { Ok(idx_u) }.boxed(),
                |_| async { Ok(None) },
                |_| Ok(None),
            )
            .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        release2.notify_one();

        let rv = v_leader.await.unwrap().unwrap();
        let ru = u_waiter.await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&rv, &verified_idx));
        assert!(Arc::ptr_eq(&ru, &unverified_idx));
    }
}
