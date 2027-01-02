// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index_core::remapping::{
    BatchRowIdRemapper, RowAddrTranslator, check_batch_remapping_entry,
};
use std::{
    collections::VecDeque,
    mem,
    ops::Bound,
    sync::{Arc, Mutex},
};

use arrow_array::{Array, ArrayRef, LargeBinaryArray, RecordBatch, StructArray, UInt8Array};
use arrow_schema::{DataType, Field, Schema, SortOptions};
use datafusion_common::{
    Column as DFColumn, DataFusionError, ScalarValue,
    config::ConfigOptions,
    tree_node::{Transformed, TreeNode},
};
#[cfg(test)]
use datafusion_execution::disk_manager::DiskManagerBuilder;
#[cfg(test)]
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_execution::{
    SendableRecordBatchStream, TaskContext, memory_pool::MemoryPool, runtime_env::RuntimeEnv,
};
use datafusion_expr::{Expr, Operator, ScalarUDF, expr::ScalarFunction};
use datafusion_physical_expr::{
    PhysicalExpr, PhysicalSortExpr, ScalarFunctionExpr,
    expressions::{Column, Literal},
};
use datafusion_physical_plan::{
    ExecutionPlan, SpillManager,
    metrics::{ExecutionPlanMetricsSet, SpillMetrics},
    projection::ProjectionExec,
    sorts::sort::SortExec,
    stream::RecordBatchStreamAdapter,
};
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use lance_arrow::json::{JsonEncoding, JsonValues, json_field};
use lance_core::deepsize::DeepSizeOf;
use lance_core::memory::cgroup_memory_limit_bytes;
use lance_datafusion_exec::exec::{
    HardCapBatchSizeExec, LanceExecutionOptions, OneShotExec, execute_plan, execute_plan_with_pool,
    resolve_scalar_pool_bytes,
};
use lance_datafusion_exec::udf::json::{
    JsonbType, json_extract_udf, json_get_bool_udf, json_get_float_udf, json_get_int_udf,
    json_get_string_udf,
};
use lance_derive::async_trait;
use lance_table::format::IndexDetailsType;
use prost::Message;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use lance_core::{
    Error, Result,
    cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache},
    error::LanceOptionExt,
};

use crate::{
    Index, IndexType,
    metrics::MetricsCollector,
    pb::JsonTargetDataType,
    registry::IndexPluginRegistry,
    scalar::{
        AnyQuery, BloomFilterQuery, CreatedIndex, IndexStore, RowIdRemapper, SargableQuery,
        ScalarIndex, ScalarIndexParams, SearchOptions, SearchResult, TextQuery, UpdateCriteria,
        bitmap::BitmapIndex,
        btree::BTreeIndex,
        expression::{IndexedExpression, ScalarIndexExpr, ScalarIndexSearch, ScalarQueryParser},
        label_list::LabelListIndex,
        memory_pool::{
            ScalarBuildReservation, ScalarMemoryStats, default_scalar_memory_pool,
            pool_limit_bytes, runtime_env_with_memory_pool,
        },
        registry::{
            BasicTrainer, QueryDomain, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria,
            TrainingOrdering, TrainingRequest, VALUE_COLUMN_NAME,
        },
    },
};

/// A JSON segment whose target index stores row ids (or, for details written
/// before `JsonIndexDetails::target_index_version` existed, whose target's domain
/// is whatever a build from that time wrote; see `legacy_target_index_version`).
pub const JSON_ROW_ID_DOMAIN_VERSION: u32 = 0;

/// A JSON segment whose target index stores physical row addresses.
///
/// The wrapper's own version carries its target's domain so that
/// `IndexMetadata::results_are_row_addrs` (which only sees the wrapper's details
/// and version) can classify the segment, and so that a build predating this
/// version, which would load the target as row-id domain, ignores the segment
/// instead of misreading it.
pub const JSON_ROW_ADDR_DOMAIN_VERSION: u32 = 1;

const JSON_INDEX_VERSION: u32 = JSON_ROW_ADDR_DOMAIN_VERSION;
/// The minor version of what the JSON index writes around its target index.
const JSON_MINOR_VERSION: u32 = 0;

/// Memory budget for batches retained while looking for the first non-null value.
/// The current batch and the spill I/O buffers are additional.
const JSON_TYPE_INFERENCE_MEMORY_LIMIT: usize = 8 * 1024 * 1024;

/// The version a build predating `JsonIndexDetails::target_index_version` used
/// when loading the target, for the targets whose format has changed since.
///
/// Those builds loaded the target at the target plugin's then-current version,
/// which for BTree, Bitmap, LabelList, NGram, and RTree was the row-id-domain
/// format. `None` for every other target, whose format has not changed since:
/// its plugin's current version is still correct.
fn legacy_target_index_version(target_details: &prost_types::Any) -> Option<u32> {
    IndexDetailsType::from_url(&target_details.type_url)?.legacy_json_target_version()
}

/// Whether `index_details` belong to a JSON index whose freshly trained segments
/// are [`JSON_ROW_ADDR_DOMAIN_VERSION`]. These include targets that migrated
/// from row IDs to addresses and targets that have always stored addresses.
/// Optimization uses this to rebuild segments with the older wrapper version
/// before combining them with a fresh address-domain segment.
pub fn wraps_row_addr_domain_target(index_details: &prost_types::Any) -> bool {
    IndexDetailsType::from_url(&index_details.type_url) == Some(IndexDetailsType::Json)
        && crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())
            .ok()
            .and_then(|details| details.target_details)
            .is_some_and(|target_details| {
                legacy_target_index_version(&target_details).is_some()
                    || lance_table::format::index_details_are_row_addrs(&target_details, 0)
            })
}

/// The JSON segment version that matches the domain of a target persisted with
/// `target_details` at `target_index_version`.
fn json_index_version_for_target(
    target_details: &prost_types::Any,
    target_index_version: u32,
) -> u32 {
    if lance_table::format::index_details_are_row_addrs(target_details, target_index_version as i32)
    {
        JSON_ROW_ADDR_DOMAIN_VERSION
    } else {
        JSON_ROW_ID_DOMAIN_VERSION
    }
}

/// Relabel a freshly trained JSON segment in the pre-migration row-id-domain
/// format.
///
/// Only valid on a dataset without stable row ids, where a row address and a row
/// id are the same value, so the target's trained data is identical in either
/// domain. Mirrors the plain BTree/Bitmap/LabelList relabeling in
/// `build_scalar_index`, and keeps such segments readable by builds that
/// predate [`JSON_ROW_ADDR_DOMAIN_VERSION`].
pub fn relabel_as_row_id_domain(created: &mut CreatedIndex) -> Result<()> {
    let mut details = crate::pb::JsonIndexDetails::decode(created.index_details.value.as_slice())?;
    let target_details = details.target_details.as_ref().expect_ok()?;
    if let Some(row_id_version) = legacy_target_index_version(target_details) {
        details.target_index_version = Some(row_id_version);
    }
    created.index_details = prost_types::Any::from_msg(&details)?;
    created.index_version = JSON_ROW_ID_DOMAIN_VERSION;
    Ok(())
}

/// A JSON index that indexes a field in a JSON column
///
/// The underlying index can be any other type of scalar index
#[derive(Debug)]
pub struct JsonIndex {
    target_index: Arc<dyn ScalarIndex>,
    path: String,
    /// The `JsonTargetDataType` this index's details recorded, held as the raw
    /// enum value so a variant this build does not recognize survives a `remap`
    /// or `update` performed by this build instead of being erased.
    ///
    /// `Unspecified` for an index built before the field existed.
    recorded_target_data_type: i32,
    target_plugin_name: Option<String>,
    /// The target contains no non-null values.
    is_target_all_null: bool,
}

impl JsonIndex {
    pub fn new(target_index: Arc<dyn ScalarIndex>, path: String) -> Self {
        Self {
            target_index,
            path,
            recorded_target_data_type: crate::pb::JsonTargetDataType::Unspecified as i32,
            target_plugin_name: None,
            is_target_all_null: false,
        }
    }

    /// Record the `JsonTargetDataType` this index's details carried.
    ///
    /// Takes the raw value straight from the decoded details rather than a
    /// parsed enum, so a value written by a newer build is carried forward
    /// untouched.
    pub fn with_target_data_type(mut self, target_data_type: i32) -> Self {
        self.recorded_target_data_type = target_data_type;
        self
    }

    /// Whether maintenance must check new values for a fallback type change.
    ///
    /// Utf8 is the fallback when training sees no values. Numeric and boolean
    /// types were learned earlier and remain usable for null-only segments.
    ///
    /// ```
    /// # use lance_index::scalar::json::JsonIndex;
    /// fn needs_source_values(index: &JsonIndex) -> bool {
    ///     index.needs_type_inference()
    /// }
    /// ```
    pub fn needs_type_inference(&self) -> bool {
        self.is_target_all_null
            && matches!(
                JsonTargetDataType::try_from(self.target_data_type_to_record()),
                Ok(JsonTargetDataType::Unspecified | JsonTargetDataType::Utf8)
            )
    }

    /// Whether newly indexed values require rebuilding this fallback target.
    ///
    /// Consumes input up to the first non-null path value without retaining
    /// batches. Null-only input and values of the existing type can be merged
    /// incrementally. A type change requires rebuilding every segment to keep
    /// their null entries in the same query domain.
    ///
    /// ```
    /// # use lance_index::scalar::json::JsonIndex;
    /// # use datafusion_execution::SendableRecordBatchStream;
    /// # async fn check(index: &JsonIndex, new_rows: SendableRecordBatchStream)
    /// #     -> lance_core::Result<bool> {
    /// index.needs_type_rebuild(new_rows).await
    /// # }
    /// ```
    pub async fn needs_type_rebuild(&self, new_data: SendableRecordBatchStream) -> Result<bool> {
        if !self.needs_type_inference() {
            return Ok(false);
        }
        let target_type = self.resolve_target_data_type()?.map(DataType::from);
        let mut values = JsonIndexPlugin::extract_json(new_data, self.path.clone())?;
        while let Some(batch) = values.try_next().await? {
            if let Some(inferred_type) = JsonIndexPlugin::infer_type_from_batch(&batch, &self.path)?
            {
                return Ok(Some(inferred_type) != target_type);
            }
        }
        Ok(false)
    }

    /// The raw `JsonTargetDataType` to write into details this index produces.
    ///
    /// Prefers what the details already recorded, so a variant this build does
    /// not recognize survives. Falls back to asking the target index, which
    /// can recover the type for an index built before the field existed.
    /// If the target cannot report its type, the value remains unspecified.
    ///
    /// Deliberately infallible: a type with no representation here is recorded
    /// as `Unspecified`, leaving details exactly as lossy as they already were,
    /// rather than failing the compaction that produced them.
    fn target_data_type_to_record(&self) -> i32 {
        if self.recorded_target_data_type != crate::pb::JsonTargetDataType::Unspecified as i32 {
            return self.recorded_target_data_type;
        }
        self.training_data_type()
            .as_ref()
            .and_then(|data_type| JsonIndexTargetType::try_from(data_type).ok())
            .map(|target_type| target_type.to_pb() as i32)
            .unwrap_or(crate::pb::JsonTargetDataType::Unspecified as i32)
    }

    /// The type the target index was trained on, including a fallback Utf8
    /// type. Returns `None` only when the type cannot be recovered.
    ///
    /// Prefers the value the details recorded. Indices built before that field
    /// existed record `Unspecified`, and so does a value this build does not
    /// recognize, so both fall back to the type the opened target can report.
    ///
    /// Unlike [`Self::target_data_type_to_record`], this errors rather than
    /// degrading when the target reports an Arrow type with no representation
    /// here, because a rebuild driven by the result must not silently use the
    /// wrong type.
    fn resolve_target_data_type(&self) -> Result<Option<JsonIndexTargetType>> {
        if let Some(recorded) = JsonIndexTargetType::from_pb(self.recorded_target_data_type) {
            return Ok(Some(recorded));
        }
        self.training_data_type()
            .as_ref()
            .map(JsonIndexTargetType::try_from)
            .transpose()
    }
}

impl DeepSizeOf for JsonIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.target_index.deep_size_of_children(context)
            + self.path.deep_size_of_children(context)
            + self.target_plugin_name.deep_size_of_children(context)
    }
}

/// Only the wrapper metadata is retained here. The target plugin owns its cache
/// representation and reconstructs it against each request's store/remapper.
#[derive(Debug, DeepSizeOf)]
struct JsonIndexState {
    path: String,
    target_data_type: i32,
    target_plugin_name: String,
    is_target_all_null: bool,
}

impl JsonIndexState {
    fn from_index(index: &dyn ScalarIndex) -> Result<Self> {
        let index = index
            .as_any()
            .downcast_ref::<JsonIndex>()
            .ok_or_else(|| Error::internal("JSON cache received a non-JSON index"))?;
        Ok(Self {
            path: index.path.clone(),
            target_data_type: index.recorded_target_data_type,
            is_target_all_null: index.is_target_all_null,
            target_plugin_name: index
                .target_plugin_name
                .clone()
                .ok_or_else(|| Error::internal("JSON cache index has no target plugin"))?,
        })
    }

    fn wrap(&self, target_index: Arc<dyn ScalarIndex>) -> Arc<dyn ScalarIndex> {
        Arc::new(JsonIndex {
            target_index,
            path: self.path.clone(),
            recorded_target_data_type: self.target_data_type,
            target_plugin_name: Some(self.target_plugin_name.clone()),
            is_target_all_null: self.is_target_all_null,
        })
    }
}

struct JsonIndexStateKey;

impl CacheKey for JsonIndexStateKey {
    type ValueType = JsonIndexState;

    fn key(&self) -> std::borrow::Cow<'_, str> {
        "state".into()
    }

    fn type_name() -> &'static str {
        "JsonIndexState"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.json-index-state-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_variant(0);
    }
}

#[async_trait]
impl Index for JsonIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn index_type(&self) -> IndexType {
        // TODO: This causes the index to appear as btree in list_indices call.  Need better logic
        // in list_indices to use details instead of index_type.
        IndexType::Scalar
    }

    async fn prewarm(&self) -> Result<()> {
        self.target_index.prewarm().await
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        self.target_index.statistics()
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        self.target_index.calculate_included_frags().await
    }
}

impl JsonIndex {
    /// The scalar index storing the extracted path values.
    ///
    /// ```
    /// # use lance_index::scalar::json::JsonIndex;
    /// fn target_type(index: &JsonIndex) -> lance_index::IndexType {
    ///     index.target_index().index_type()
    /// }
    /// ```
    pub fn target_index(&self) -> &Arc<dyn ScalarIndex> {
        &self.target_index
    }

    /// Extract and order new path values using the persisted target type.
    /// Used by both single-segment updates and multi-segment merges.
    ///
    /// ```
    /// # use lance_index::scalar::{json::JsonIndex, IndexStore, CreatedIndex};
    /// # use datafusion_execution::SendableRecordBatchStream;
    /// # async fn update(index: &JsonIndex, data: SendableRecordBatchStream,
    /// #                 store: &dyn IndexStore) -> lance_core::Result<CreatedIndex> {
    /// let values = index.prepare_update_data(data).await?;
    /// let target = index.target_index().update(values, store, None).await?;
    /// index.wrap_target(target)
    /// # }
    /// ```
    pub async fn prepare_update_data(
        &self,
        new_data: SendableRecordBatchStream,
    ) -> Result<SendableRecordBatchStream> {
        self.prepare_update_data_with_memory_pool(new_data, None)
            .await
    }

    #[doc(hidden)]
    pub async fn prepare_update_data_with_memory_pool(
        &self,
        new_data: SendableRecordBatchStream,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<SendableRecordBatchStream> {
        let target_criteria = self.target_index.update_criteria().data_criteria;
        let target_type = self.resolve_target_data_type()?.map(DataType::from).ok_or_else(|| {
            Error::not_supported(format!(
                "JSON index updates for path '{}' cannot recover the training data type of target index {}",
                self.path,
                self.target_index.index_type()
            ))
        })?;
        let new_data = JsonIndexPlugin::extract_json(new_data, self.path.clone())?;
        let new_data =
            JsonIndexPlugin::convert_stream_by_type(new_data, target_type, self.path.clone())?;
        let new_data = if target_criteria.ordering == TrainingOrdering::Values {
            JsonIndexPlugin::sort_stream_by_value_with_pool(new_data, memory_pool).await?
        } else {
            new_data
        };
        Ok(new_data)
    }

    /// Preserve the JSON path and value type around a rewritten target index.
    /// See [`Self::prepare_update_data`] for an example.
    pub fn wrap_target(&self, target_created: CreatedIndex) -> Result<CreatedIndex> {
        let index_version = json_index_version_for_target(
            &target_created.index_details,
            target_created.index_version,
        );
        let json_details = crate::pb::JsonIndexDetails {
            path: self.path.clone(),
            target_details: Some(target_created.index_details),
            target_data_type: self.target_data_type_to_record(),
            target_index_version: Some(target_created.index_version),
        };
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&json_details)?,
            index_version,
            files: target_created.files,
        })
    }
}

#[async_trait]
impl ScalarIndex for JsonIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query.as_any().downcast_ref::<JsonQuery>().unwrap();
        self.target_index
            .search_with_options(query.target_query.as_ref(), options, metrics)
            .await
    }

    fn lookup<'a>(
        &'a self,
        keys: ArrayRef,
        metrics: &'a dyn MetricsCollector,
    ) -> Result<BoxStream<'a, Result<RecordBatch>>> {
        self.target_index.lookup(keys, metrics)
    }

    fn results_are_row_addresses(&self) -> bool {
        self.target_index.results_are_row_addresses()
    }

    #[allow(deprecated)]
    fn can_remap(&self) -> bool {
        self.target_index.can_remap()
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("JSON remap")?;
        let target_created = self.target_index.remap(mapping, dest_store).await?;
        self.wrap_target(target_created)
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("JSON remap")?;
        let target_created = self
            .target_index
            .remap_streaming(translator, dest_store)
            .await?;
        self.wrap_target(target_created)
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<super::OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("JSON update")?;
        let pool = default_scalar_memory_pool();
        let new_data = self
            .prepare_update_data_with_memory_pool(new_data, Some(Arc::clone(&pool)))
            .await?;
        let target_created = if let Some(btree) =
            self.target_index.as_any().downcast_ref::<BTreeIndex>()
        {
            BTreeIndex::merge_segments_with_memory_pool(
                &[Arc::new(btree.clone())],
                new_data,
                dest_store,
                &[old_data_filter],
                pool,
            )
            .await?
        } else if let Some(bitmap) = self.target_index.as_any().downcast_ref::<BitmapIndex>() {
            BitmapIndex::merge_segments_with_memory_pool(
                &[Arc::new(bitmap.clone())],
                new_data,
                dest_store,
                &[old_data_filter],
                pool,
            )
            .await?
        } else if let Some(label_list) = self.target_index.as_any().downcast_ref::<LabelListIndex>()
        {
            LabelListIndex::merge_segments_with_memory_pool(
                &[label_list],
                Some(new_data),
                dest_store,
                &[old_data_filter],
                &crate::progress::NoopIndexBuildProgress,
                pool,
            )
            .await?
        } else {
            self.target_index
                .update(new_data, dest_store, old_data_filter)
                .await?
        };
        self.wrap_target(target_created)
    }

    fn update_criteria(&self) -> UpdateCriteria {
        let target_criteria = self.target_index.update_criteria();
        UpdateCriteria {
            // The maintenance planner checks new values for a type change
            // before deciding whether the fallback target needs rebuilding.
            requires_old_data: target_criteria.requires_old_data,
            data_criteria: json_scan_criteria(&target_criteria.data_criteria),
        }
    }

    async fn is_all_null(&self) -> Result<bool> {
        Ok(self.is_target_all_null)
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        let target_params = self.target_index.derive_index_params()?;
        let params = JsonIndexParameters {
            target_data_type: if self.needs_type_inference() {
                None
            } else {
                self.resolve_target_data_type()?
            },
            ..JsonIndexParameters::new(self.path.clone(), target_params)
        };
        Ok(params.into())
    }

    fn training_data_type(&self) -> Option<DataType> {
        self.target_index.training_data_type().or_else(|| {
            // NGram postings do not record the input type, but JSON trains
            // NGram targets on Utf8, even when older wrappers omitted it.
            (self.recorded_target_data_type == JsonTargetDataType::Unspecified as i32
                && self.target_index.index_type() == IndexType::NGram)
                .then_some(DataType::Utf8)
        })
    }
}

/// Parameters for a [`JsonIndex`]
#[derive(Debug, Serialize, Deserialize)]
pub struct JsonIndexParameters {
    target_index_type: String,
    target_index_parameters: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_data_type: Option<JsonIndexTargetType>,
    path: String,
}

impl JsonIndexParameters {
    /// Index the scalar values at `path` with the specified target index and its options.
    /// The initial build infers the scalar type from the data. Use the same path literal
    /// in query predicates.
    ///
    /// Convert the result to [`ScalarIndexParams`] for use with [`IndexType::Scalar`].
    ///
    /// ```
    /// use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams, json::JsonIndexParameters};
    ///
    /// let target = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    /// let params: ScalarIndexParams = JsonIndexParameters::new("status", target).into();
    /// assert_eq!(params.index_type, "json");
    /// ```
    pub fn new(path: impl Into<String>, target: ScalarIndexParams) -> Self {
        Self {
            target_index_type: target.index_type,
            target_index_parameters: target.params,
            target_data_type: None,
            path: path.into(),
        }
    }
}

impl From<JsonIndexParameters> for ScalarIndexParams {
    fn from(params: JsonIndexParameters) -> Self {
        Self::new("json".to_string()).with_params(&params)
    }
}

/// The target index type named by a JSON index's own serialized parameters
/// (the `params` field of the `ScalarIndexParams` that `JsonIndex::derive_index_params`
/// returns -- not the target's own params). `None` if `params_json` doesn't parse as
/// [`JsonIndexParameters`].
pub fn json_wrapped_target_type(params_json: &str) -> Option<String> {
    serde_json::from_str::<JsonIndexParameters>(params_json)
        .ok()
        .map(|parameters| parameters.target_index_type)
}

/// The Arrow type a JSON index decodes the value at its path into, and trains
/// its target index on.
///
/// `LargeBinary` is retained only to read parameters derived from legacy JSON
/// indices whose arrays or objects were indexed as binary values. Current JSON
/// index creation accepts scalar paths only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum JsonIndexTargetType {
    Boolean,
    Int64,
    Float64,
    Utf8,
    // Retained for parameters derived from legacy array/object indices.
    LargeBinary,
}

impl JsonIndexTargetType {
    /// The matching protobuf variant, for writing into `JsonIndexDetails`.
    fn to_pb(self) -> crate::pb::JsonTargetDataType {
        match self {
            Self::Boolean => crate::pb::JsonTargetDataType::Boolean,
            Self::Int64 => crate::pb::JsonTargetDataType::Int64,
            Self::Float64 => crate::pb::JsonTargetDataType::Float64,
            Self::Utf8 => crate::pb::JsonTargetDataType::Utf8,
            Self::LargeBinary => crate::pb::JsonTargetDataType::LargeBinary,
        }
    }

    /// The type recorded by a raw `JsonTargetDataType` value, or `None` if it
    /// records no type.
    ///
    /// `None` covers both `Unspecified`, written by builds that predate the
    /// field, and any variant added after this build, which it cannot act on
    /// but must not mistake for a type it knows.
    fn from_pb(value: i32) -> Option<Self> {
        match crate::pb::JsonTargetDataType::try_from(value).ok()? {
            crate::pb::JsonTargetDataType::Unspecified => None,
            crate::pb::JsonTargetDataType::Boolean => Some(Self::Boolean),
            crate::pb::JsonTargetDataType::Int64 => Some(Self::Int64),
            crate::pb::JsonTargetDataType::Float64 => Some(Self::Float64),
            crate::pb::JsonTargetDataType::Utf8 => Some(Self::Utf8),
            crate::pb::JsonTargetDataType::LargeBinary => Some(Self::LargeBinary),
        }
    }

    /// The name used for this type in `details_as_json`, and so in the details
    /// a `list_indices` response reports.
    fn as_json_name(self) -> &'static str {
        match self {
            Self::Boolean => "boolean",
            Self::Int64 => "int64",
            Self::Float64 => "float64",
            Self::Utf8 => "utf8",
            Self::LargeBinary => "large_binary",
        }
    }
}

impl TryFrom<&DataType> for JsonIndexTargetType {
    type Error = Error;

    fn try_from(data_type: &DataType) -> Result<Self> {
        match data_type {
            DataType::Boolean => Ok(Self::Boolean),
            DataType::Int64 => Ok(Self::Int64),
            DataType::Float64 => Ok(Self::Float64),
            DataType::Utf8 => Ok(Self::Utf8),
            DataType::LargeBinary => Ok(Self::LargeBinary),
            _ => Err(Error::not_supported(format!(
                "JSON index target data type {data_type:?} cannot be preserved for rebuilds"
            ))),
        }
    }
}

impl From<JsonIndexTargetType> for DataType {
    fn from(data_type: JsonIndexTargetType) -> Self {
        match data_type {
            JsonIndexTargetType::Boolean => Self::Boolean,
            JsonIndexTargetType::Int64 => Self::Int64,
            JsonIndexTargetType::Float64 => Self::Float64,
            JsonIndexTargetType::Utf8 => Self::Utf8,
            JsonIndexTargetType::LargeBinary => Self::LargeBinary,
        }
    }
}

// TODO: Do we really need to wrap the query or could we just return the target query directly?
//
// I think the only thing we really gain is a different format impl (e.g. it shows up as a json query
// in the explain plan) but I don't know if that helps the user much.
/// A predicate evaluated by an index on a value extracted from a JSON column.
///
/// The path and target query are exposed so distributed planners can preserve
/// the extraction boundary when encoding the native index search. For row
/// evaluation, preserve the expression returned by [`AnyQuery::to_expr`]:
/// a serialized JSON comparison and a typed accessor can seek the same keys.
///
/// ```
/// use std::sync::Arc;
/// use lance_index::scalar::{SargableQuery, json::JsonQuery};
///
/// let query = JsonQuery::new(Arc::new(SargableQuery::IsNull()), "address.city".into());
/// let rebuilt = JsonQuery::new(query.target_query().clone(), query.path().to_owned());
/// assert_eq!(query, rebuilt);
/// ```
#[derive(Debug, Clone)]
pub struct JsonQuery {
    target_query: Arc<dyn AnyQuery>,
    path: String,
    // Row evaluation needs the serialized literals for json_extract, including
    // on uncovered fragments whose JSON values can have a different type.
    serialized_predicate: Option<Box<SargableQuery>>,
}

impl JsonQuery {
    pub fn new(target_query: Arc<dyn AnyQuery>, path: String) -> Self {
        Self {
            target_query,
            path,
            serialized_predicate: None,
        }
    }

    /// The JSON path used to extract the values searched by the target index.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The typed predicate applied to the extracted JSON values.
    pub fn target_query(&self) -> &Arc<dyn AnyQuery> {
        &self.target_query
    }

    /// The type of the value at `path` that the wrapped query compares against.
    ///
    /// A JSON-wrapped predicate is routed from a typed accessor
    /// (`json_get_int(json, 'count') = 7`) whose type the analyzer also used to
    /// coerce the literal the target query carries. Recovering the type from
    /// the wrapped query therefore rebuilds the accessor the original predicate
    /// used, which is exactly what a recheck filter must evaluate. Returns
    /// `None` for queries that carry no value type (e.g. `IS NULL`).
    fn target_value_type(&self) -> Option<DataType> {
        fn bound_value_type(bound: &Bound<ScalarValue>) -> Option<DataType> {
            match bound {
                Bound::Included(value) | Bound::Excluded(value) => Some(value.data_type()),
                Bound::Unbounded => None,
            }
        }
        let query = self.target_query.as_any();
        if query.downcast_ref::<TextQuery>().is_some() {
            // `json_get_string` is the only routable reference for a text target.
            return Some(DataType::Utf8);
        }
        if let Some(query) = query.downcast_ref::<BloomFilterQuery>() {
            return match query {
                BloomFilterQuery::Equals(value) => Some(value.data_type()),
                BloomFilterQuery::IsIn(values) => Some(values.data_type().clone()),
                BloomFilterQuery::IsNull() => None,
            };
        }
        if let Some(query) = query.downcast_ref::<SargableQuery>() {
            return match query {
                SargableQuery::Equals(value) => Some(value.data_type()),
                SargableQuery::IsIn(values) => Some(values.data_type().clone()),
                SargableQuery::LikePrefix(prefix) => Some(prefix.data_type()),
                SargableQuery::FullTextSearch(_) => Some(DataType::Utf8),
                SargableQuery::IsNull() => None,
                SargableQuery::Range(low, high) => {
                    bound_value_type(low).or_else(|| bound_value_type(high))
                }
            };
        }
        None
    }

    /// The typed accessor expression that evaluates the value this query's
    /// target index keys on: `json_get_<type>(col, path)`.
    fn accessor_expr(&self, col: &str) -> Expr {
        let accessor = match self.target_value_type() {
            Some(value_type) if value_type.is_integer() => json_get_int_udf(),
            Some(value_type) if value_type.is_floating() => json_get_float_udf(),
            Some(DataType::Boolean) => json_get_bool_udf(),
            // String-typed targets, and queries with no recoverable value type
            // (`IS NULL`), recheck through the string accessor. On the strings,
            // numbers and booleans a scalar target indexes, it is null exactly
            // where the value is missing or JSON null.
            _ => json_get_string_udf(),
        };
        Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(accessor),
            args: vec![
                Expr::Column(DFColumn::new_unqualified(col.to_string())),
                Expr::Literal(ScalarValue::Utf8(Some(self.path.clone())), None),
            ],
        })
    }
}

impl PartialEq for JsonQuery {
    fn eq(&self, other: &Self) -> bool {
        self.target_query.dyn_eq(other.target_query.as_ref())
            && self.path == other.path
            && self.serialized_predicate == other.serialized_predicate
    }
}

impl AnyQuery for JsonQuery {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn format(&self, col: &str) -> String {
        format!("Json({}->{})", self.target_query.format(col), self.path)
    }

    fn to_expr(&self, col: String) -> Expr {
        let (target_expr, accessor) = if let Some(predicate) = &self.serialized_predicate {
            let accessor = json_extract_udf().call(vec![
                Expr::Column(DFColumn::new_unqualified(col.clone())),
                Expr::Literal(ScalarValue::Utf8(Some(self.path.clone())), None),
            ]);
            (predicate.to_expr(col.clone()), accessor)
        } else {
            (
                self.target_query.to_expr(col.clone()),
                self.accessor_expr(&col),
            )
        };
        // The target query's expression references the raw JSON column, but the
        // index keys on the value at `path`: swap every unqualified reference to
        // the column for the typed accessor so the recheck filter evaluates the
        // same value the index searched.
        target_expr
            .transform_up(|node| match node {
                Expr::Column(column) if column.relation.is_none() && column.name == col => {
                    Ok(Transformed::yes(accessor.clone()))
                }
                other => Ok(Transformed::no(other)),
            })
            // The closure above never returns Err, so the only failure mode of
            // `transform_up` (a closure error) cannot occur.
            .expect("column substitution cannot fail")
            .data
    }

    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
        match other.as_any().downcast_ref::<Self>() {
            Some(o) => self == o,
            None => false,
        }
    }

    fn reports_null_rows(&self) -> bool {
        self.serialized_predicate.is_none() && self.target_query.reports_null_rows()
    }
}

#[derive(Debug)]
pub struct JsonQueryParser {
    path: String,
    target_parser: Box<dyn ScalarQueryParser>,
    /// The Arrow type the JSON index recorded for the value at `path`, when
    /// known. A typed accessor only has the same meaning as the target index
    /// when it produces this type, so a different accessor must fall back to a
    /// scan instead of querying keys of another type.
    recorded_target_type: Option<DataType>,
}

impl JsonQueryParser {
    pub fn new(path: String, target_parser: Box<dyn ScalarQueryParser>) -> Self {
        Self {
            path,
            target_parser,
            recorded_target_type: None,
        }
    }

    /// Compare typed accessors against the type this parser was built for: the
    /// one recorded in the details, or the one recovered from the target when
    /// the details predate the field.
    pub(crate) fn with_recorded_target_type(mut self, target_type: Option<DataType>) -> Self {
        self.recorded_target_type = target_type;
        self
    }

    fn wrap_search(&self, target_expr: IndexedExpression) -> IndexedExpression {
        if let Some(scalar_query) = target_expr.scalar_query {
            let scalar_query = match scalar_query {
                ScalarIndexExpr::Query(ScalarIndexSearch {
                    column,
                    index_name,
                    index_type,
                    query,
                    needs_recheck,
                    fragment_bitmap,
                }) => ScalarIndexExpr::Query(ScalarIndexSearch {
                    column,
                    index_name,
                    index_type,
                    query: Arc::new(JsonQuery::new(query, self.path.clone())),
                    needs_recheck,
                    fragment_bitmap,
                }),
                // This code path should only be hit on leaf expr
                _ => unreachable!(),
            };
            IndexedExpression {
                scalar_query: Some(scalar_query),
                refine_expr: target_expr.refine_expr,
            }
        } else {
            target_expr
        }
    }

    fn decode_equality_key(&self, text: &str) -> Option<ScalarValue> {
        // json_extract serializes with serde_json's compact formatter. Require
        // its exact spelling so whitespace and alternate escapes remain distinct.
        match self.recorded_target_type.as_ref()? {
            DataType::Utf8 => {
                let value: String = serde_json::from_str(text).ok()?;
                (serde_json::to_string(&value).ok()? == text)
                    .then_some(ScalarValue::Utf8(Some(value)))
            }
            DataType::Int64 => {
                let value: i64 = text.parse().ok()?;
                (value.to_string() == text).then_some(ScalarValue::Int64(Some(value)))
            }
            DataType::Boolean => Some(ScalarValue::Boolean(Some(text.parse().ok()?))),
            // Float64 keys can represent several JSON spellings (2 and 2.0)
            // and can round larger integers.
            _ => None,
        }
    }

    fn path_matches_typed_accessor(path: &str) -> bool {
        // A bare number is an object field in JSONPath but a root-array index in
        // the typed accessors, so its meaning also depends on the input value.
        if path.parse::<usize>().is_ok() {
            return false;
        }
        let Ok(json_path) = lance_jsonb::jsonpath::parse_json_path(path.as_bytes()) else {
            return false;
        };

        matches!(
            json_path.paths.as_slice(),
            [lance_jsonb::jsonpath::Path::DotField(field)] if field.as_ref() == path
        )
    }
}

impl ScalarQueryParser for JsonQueryParser {
    fn visit_projected_equality(
        &self,
        column: &str,
        projection: &ScalarFunction,
        literals: &[Expr],
    ) -> Option<IndexedExpression> {
        let [source, Expr::Literal(ScalarValue::Utf8(Some(path)), _)] = projection.args.as_slice()
        else {
            return None;
        };
        // Training and json_extract call the same JSONPath selector.
        if projection.func.as_ref() != &json_extract_udf()
            || path != &self.path
            || literals.is_empty()
        {
            return None;
        }
        let key_type = self.recorded_target_type.as_ref()?;
        if self
            .target_parser
            .is_valid_reference(source, key_type)
            .as_ref()
            != Some(key_type)
        {
            return None;
        }
        let mut keys = Vec::with_capacity(literals.len());
        let mut serialized = Vec::with_capacity(literals.len());
        for literal in literals {
            let Expr::Literal(value, _) = literal else {
                return None;
            };
            let text = value.try_as_str()??;
            keys.push(self.decode_equality_key(text)?);
            serialized.push(value.clone());
        }
        let (target, predicate) = if let [key] = keys.as_slice() {
            (
                self.target_parser
                    .visit_comparison(column, key, &Operator::Eq)?,
                SargableQuery::Equals(serialized.pop()?),
            )
        } else {
            (
                self.target_parser.visit_in_list(column, &keys)?,
                SargableQuery::IsIn(ScalarValue::iter_to_array(serialized).ok()?),
            )
        };
        let Some(ScalarIndexExpr::Query(mut search)) = target.scalar_query else {
            return None;
        };
        if target.refine_expr.is_some() {
            return None;
        }
        search.query = Arc::new(JsonQuery {
            target_query: search.query,
            path: self.path.clone(),
            serialized_predicate: Some(Box::new(predicate)),
        });
        // Old Utf8 targets can store both a number and a string as the same
        // key. Even an exact BTree hit must retain the serialized predicate
        // as a row filter. It also prevents negating the candidate set: JSON
        // null and a missing path share a null key but compare differently.
        let refine_expr = search.query.to_expr(column.to_owned());
        search.needs_recheck = true;
        Some(IndexedExpression {
            scalar_query: Some(ScalarIndexExpr::Query(search)),
            refine_expr: Some(refine_expr),
        })
    }

    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        self.target_parser
            .visit_between(column, low, high)
            .map(|target_expr| self.wrap_search(target_expr))
    }
    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        self.target_parser
            .visit_in_list(column, in_list)
            .map(|target_expr| self.wrap_search(target_expr))
    }
    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        self.target_parser
            .visit_is_bool(column, value)
            .map(|target_expr| self.wrap_search(target_expr))
    }
    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        self.target_parser
            .visit_is_null(column)
            .map(|target_expr| self.wrap_search(target_expr))
    }
    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        self.target_parser
            .visit_comparison(column, value, op)
            .map(|target_expr| self.wrap_search(target_expr))
    }
    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        self.target_parser
            .visit_scalar_function(column, data_type, func, args)
            .map(|target_expr| self.wrap_search(target_expr))
    }

    // TODO: maybe we should address it by https://github.com/lance-format/lance/issues/4624
    fn is_valid_reference(&self, func: &Expr, _data_type: &DataType) -> Option<DataType> {
        match func {
            Expr::ScalarFunction(udf) => {
                // json_extract uses visit_projected_equality because matching it
                // also depends on the operator and serialized literals.
                let value_type = match udf.name() {
                    "json_get_int" => DataType::Int64,
                    "json_get_float" => DataType::Float64,
                    "json_get_bool" => DataType::Boolean,
                    "json_get_string" => DataType::Utf8,
                    _ => return None,
                };
                if udf.args.len() != 2 {
                    return None;
                }
                // Index training evaluates `self.path` as JSONPath, while typed accessors
                // perform one literal object-key lookup (or a root-array index lookup).
                // These operations are equivalent only when the path parses as one bare
                // object key with no normalization. In particular, `$.user.age` and
                // `user.age` must fall back to a scan instead of querying nested index keys.
                if !Self::path_matches_typed_accessor(&self.path) {
                    return None;
                }
                // We already know index 0 is a column reference to the column so we just need to
                // ensure that index 1 matches our path
                match &udf.args[1] {
                    Expr::Literal(ScalarValue::Utf8(Some(path)), _) if path == &self.path => {
                        // The accessor and the target index must decode the path into the same
                        // type. Typed accessors coerce values (for example, `json_get_int`
                        // rounds floats and `json_get_string` renders numbers as text), while
                        // the index stores only the recorded target type. A predicate on a
                        // different type cannot be answered from those keys; in particular,
                        // `IS NULL` would disagree on values the accessor cannot convert.
                        // Leave it to the scan so the original predicate decides.
                        if let Some(target_type) = self.recorded_target_type.as_ref()
                            && target_type != &value_type
                        {
                            return None;
                        }
                        Some(value_type)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

pub struct JsonTrainingRequest {
    parameters: JsonIndexParameters,
    target_request: Box<dyn TrainingRequest>,
    criteria: TrainingCriteria,
    memory_pool: Option<Arc<dyn MemoryPool>>,
}

fn json_scan_criteria(target_criteria: &TrainingCriteria) -> TrainingCriteria {
    let mut criteria = target_criteria.clone();
    if criteria.ordering == TrainingOrdering::Values {
        // The scanner can only order the raw JSON column. The JSON wrapper sorts
        // the extracted path value before passing it to the target index.
        criteria.ordering = TrainingOrdering::None;
    }
    criteria
}

impl JsonTrainingRequest {
    pub fn new(parameters: JsonIndexParameters, target_request: Box<dyn TrainingRequest>) -> Self {
        let criteria = json_scan_criteria(target_request.criteria());
        Self {
            parameters,
            target_request,
            criteria,
            memory_pool: None,
        }
    }
}

impl TrainingRequest for JsonTrainingRequest {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }

    fn set_memory_pool(&mut self, pool: Arc<dyn MemoryPool>) {
        self.target_request.set_memory_pool(Arc::clone(&pool));
        self.memory_pool = Some(pool);
    }
}

/// Plugin implementation for a [`JsonIndex`]
#[derive(Default)]
pub struct JsonIndexPlugin {
    registry: Mutex<Option<Arc<IndexPluginRegistry>>>,
}

impl std::fmt::Debug for JsonIndexPlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JsonIndexPlugin")
    }
}

impl JsonIndexPlugin {
    fn registry(&self) -> Result<Arc<IndexPluginRegistry>> {
        Ok(self.registry.lock().unwrap().as_ref().expect_ok()?.clone())
    }

    /// Present the indexed JSON column as JSONB, the encoding the JSON path
    /// functions read, whichever encoding it arrives in.
    fn jsonb_values(data: SendableRecordBatchStream) -> Result<SendableRecordBatchStream> {
        let schema = data.schema();
        let (value_idx, value_field) = schema.column_with_name(VALUE_COLUMN_NAME).expect_ok()?;
        if JsonEncoding::of_field(value_field) != Some(JsonEncoding::Text) {
            return Ok(data);
        }
        let value_field = value_field.clone();
        let mut fields = schema.fields().to_vec();
        fields[value_idx] = Arc::new(json_field(VALUE_COLUMN_NAME, value_field.is_nullable()));
        let jsonb_schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
        let output_schema = jsonb_schema.clone();
        let stream = data.map(move |batch| {
            let batch = batch?;
            let values = JsonValues::try_new(&value_field, batch.column(value_idx))
                .expect("the value field holds JSON text")
                .to_jsonb()?;
            let mut columns = batch.columns().to_vec();
            columns[value_idx] = Arc::new(values);
            Ok(RecordBatch::try_new(jsonb_schema.clone(), columns)?)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            output_schema,
            stream,
        )))
    }

    /// Extract a JSON path and its type tag while preserving all row-location columns.
    fn extract_json(
        data: SendableRecordBatchStream,
        path: String,
    ) -> Result<SendableRecordBatchStream> {
        let input = Arc::new(OneShotExec::new(Self::jsonb_values(data)?));
        let input_schema = input.schema();
        let value_column_idx = input_schema
            .column_with_name(VALUE_COLUMN_NAME)
            .expect_ok()?
            .0;

        // Call json_extract_with_type UDF
        let mut exprs: Vec<(Arc<dyn PhysicalExpr>, String)> =
            Vec::with_capacity(input_schema.fields().len());
        exprs.push((
            Arc::new(ScalarFunctionExpr::try_new(
                Arc::new(lance_datafusion_exec::udf::json::json_extract_with_type_udf()),
                vec![
                    Arc::new(Column::new(VALUE_COLUMN_NAME, value_column_idx)),
                    Arc::new(Literal::new(ScalarValue::Utf8(Some(path)))),
                ],
                &input_schema,
                Arc::new(ConfigOptions::default()),
            )?) as Arc<dyn PhysicalExpr>,
            "json_result".to_string(),
        ));
        for (column_idx, field) in input_schema.fields().iter().enumerate() {
            if field.name() != VALUE_COLUMN_NAME {
                exprs.push((
                    Arc::new(Column::new(field.name(), column_idx)) as Arc<dyn PhysicalExpr>,
                    field.name().clone(),
                ));
            }
        }

        let project = ProjectionExec::try_new(exprs, input)?;
        project
            .execute(0, Arc::new(TaskContext::default()))
            .map_err(Into::into)
    }

    fn infer_type_from_batch(batch: &RecordBatch, path: &str) -> Result<Option<DataType>> {
        let json_result_column = batch
            .column_by_name("json_result")
            .ok_or_else(|| Error::invalid_input_source("Missing json_result column".into()))?;
        let struct_array = json_result_column
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| Error::invalid_input_source("json_result is not a struct".into()))?;
        let type_array = struct_array
            .column_by_name("type_tag")
            .ok_or_else(|| Error::invalid_input_source("Missing type_tag column in struct".into()))?
            .as_any()
            .downcast_ref::<UInt8Array>()
            .ok_or_else(|| Error::invalid_input_source("type_tag is not UInt8".into()))?;

        for type_tag in type_array.iter().flatten() {
            let jsonb_type = JsonbType::from_u8(type_tag).ok_or_else(|| {
                Error::invalid_input_source(
                    format!("JSON path '{path}' produced invalid type tag {type_tag}").into(),
                )
            })?;
            let data_type = match jsonb_type {
                JsonbType::Null => continue,
                JsonbType::Boolean => DataType::Boolean,
                JsonbType::Int64 => DataType::Int64,
                JsonbType::Float64 => DataType::Float64,
                JsonbType::String => DataType::Utf8,
                JsonbType::Array | JsonbType::Object => {
                    return Err(Error::invalid_input(format!(
                        "Cannot create a JSON index for JSON path '{path}' with JSON type {jsonb_type:?}; only scalar values are supported"
                    )));
                }
            };
            return Ok(Some(data_type));
        }
        Ok(None)
    }

    /// Infer the type from the first non-null value and replay the consumed prefix.
    async fn infer_json_type(
        stream: SendableRecordBatchStream,
        path: &str,
        memory_limit: usize,
        runtime: Arc<RuntimeEnv>,
    ) -> Result<(SendableRecordBatchStream, DataType)> {
        fn batch_mem_bytes(batch: &RecordBatch) -> usize {
            batch
                .get_array_memory_size()
                .saturating_add(mem::size_of::<RecordBatch>())
                .saturating_add(mem::size_of_val(batch.columns()))
        }

        let schema = stream.schema();
        let mut stream = stream.fuse();
        let memory_pool = Arc::clone(&runtime.memory_pool);
        let metrics = ExecutionPlanMetricsSet::new();
        let spill_manager =
            SpillManager::new(runtime, SpillMetrics::new(&metrics, 0), schema.clone());
        let stats = Arc::new(ScalarMemoryStats::default());
        let mut reservation = ScalarBuildReservation::new(
            Arc::clone(&memory_pool),
            "JsonTypeInference",
            Arc::clone(&stats),
        );
        let mut buffered_batches: VecDeque<(RecordBatch, usize)> = VecDeque::new();
        let mut buffered_bytes = 0usize;
        let mut spill_file = None;

        let (typed_batch, inferred_type) = loop {
            let Some(batch) = stream.try_next().await? else {
                break (None, DataType::Utf8);
            };
            if let Some(data_type) = Self::infer_type_from_batch(&batch, path)? {
                break (Some(batch), data_type);
            }

            let batch_bytes = batch_mem_bytes(&batch);
            if spill_file.is_none()
                && buffered_bytes.saturating_add(batch_bytes) <= memory_limit
                && reservation.try_grow(batch_bytes).is_ok()
            {
                buffered_bytes = buffered_bytes.saturating_add(batch_bytes);
                buffered_batches.push_back((batch, batch_bytes));
                continue;
            }

            let manager = spill_manager.clone();
            let file = spill_file.take();
            let buffered = mem::take(&mut buffered_batches);
            let spill_guard = if buffered_bytes > 0 {
                buffered_bytes = 0;
                Some(mem::replace(
                    &mut reservation,
                    ScalarBuildReservation::new(
                        Arc::clone(&memory_pool),
                        "JsonTypeInference",
                        Arc::clone(&stats),
                    ),
                ))
            } else {
                None
            };
            // Move the reservation guard into `spawn_blocking` so it stays held
            // until every buffered batch and `batch` are written and dropped,
            // even if the async caller is cancelled mid-spill.
            spill_file = Some(
                tokio::task::spawn_blocking(move || {
                    let _spill_guard = spill_guard;
                    let mut file = match file {
                        Some(file) => file,
                        None => manager.create_in_progress_file("JSON index type inference")?,
                    };
                    for (buffered_batch, _) in buffered {
                        file.append_batch(&buffered_batch)?;
                    }
                    file.append_batch(&batch)?;
                    drop(batch);
                    Ok::<_, DataFusionError>(file)
                })
                .await??,
            );
        };

        let mut spilled_prefix_file = spill_file;
        if let Some(batch) = typed_batch {
            if let Some(file) = spilled_prefix_file.take() {
                // Append `typed_batch` as the final spilled batch so the
                // in-memory prefix reservation stays at 0 during replay.
                spilled_prefix_file = Some(
                    tokio::task::spawn_blocking(move || {
                        let mut file = file;
                        file.append_batch(&batch)?;
                        drop(batch);
                        Ok::<_, DataFusionError>(file)
                    })
                    .await??,
                );
            } else {
                let batch_bytes = batch_mem_bytes(&batch);
                if buffered_bytes.saturating_add(batch_bytes) <= memory_limit
                    && reservation.try_grow(batch_bytes).is_ok()
                {
                    buffered_batches.push_back((batch, batch_bytes));
                } else {
                    // Spill buffered prefix (if any) together with `typed_batch`
                    // so even a wide first matching batch (empty prefix) is
                    // never retained unreserved in the replay stream.
                    let manager = spill_manager.clone();
                    let buffered = mem::take(&mut buffered_batches);
                    let spill_guard = if reservation.size() > 0 {
                        Some(mem::replace(
                            &mut reservation,
                            ScalarBuildReservation::new(
                                Arc::clone(&memory_pool),
                                "JsonTypeInference",
                                Arc::clone(&stats),
                            ),
                        ))
                    } else {
                        None
                    };
                    spilled_prefix_file = Some(
                        tokio::task::spawn_blocking(move || {
                            let _spill_guard = spill_guard;
                            let mut file =
                                manager.create_in_progress_file("JSON index type inference")?;
                            for (buffered_batch, _) in buffered {
                                file.append_batch(&buffered_batch)?;
                            }
                            file.append_batch(&batch)?;
                            drop(batch);
                            Ok::<_, DataFusionError>(file)
                        })
                        .await??,
                    );
                }
            }
        }

        let prefix: BoxStream<'static, _> = if let Some(mut file) = spilled_prefix_file {
            drop(reservation);
            let file = tokio::task::spawn_blocking(move || file.finish())
                .await??
                .ok_or_else(|| Error::internal("JSON inference spill contained no batches"))?;
            spill_manager.read_spill_as_stream_unbuffered(file, None)?
        } else {
            futures::stream::unfold(
                (buffered_batches, reservation),
                |(mut batches, mut reservation)| async move {
                    let (batch, bytes) = batches.pop_front()?;
                    reservation.shrink(bytes);
                    Some((Ok(batch), (batches, reservation)))
                },
            )
            .boxed()
        };
        let replay = prefix.chain(stream);
        Ok((
            Box::pin(RecordBatchStreamAdapter::new(schema, replay)),
            inferred_type,
        ))
    }

    fn validate_json_types(
        binary_array: &LargeBinaryArray,
        type_array: &UInt8Array,
        target_type: &DataType,
        path: &str,
    ) -> Result<()> {
        for index in 0..binary_array.len() {
            if binary_array.is_null(index) {
                continue;
            }
            if type_array.is_null(index) {
                return Err(Error::invalid_input_source(
                    format!(
                        "JSON path '{path}' has a value at batch row {index} without a type tag"
                    )
                    .into(),
                ));
            }
            let type_tag = type_array.value(index);
            let actual_type = JsonbType::from_u8(type_tag).ok_or_else(|| {
                Error::invalid_input_source(
                    format!(
                        "JSON path '{path}' produced invalid type tag {type_tag} at batch row {index}"
                    )
                    .into(),
                )
            })?;
            if actual_type == JsonbType::Null {
                continue;
            }
            let is_compatible = match target_type {
                DataType::Boolean => actual_type == JsonbType::Boolean,
                DataType::Int64 => actual_type == JsonbType::Int64,
                DataType::Float64 => {
                    matches!(actual_type, JsonbType::Int64 | JsonbType::Float64)
                }
                DataType::Utf8 => actual_type == JsonbType::String,
                DataType::LargeBinary => {
                    matches!(actual_type, JsonbType::Array | JsonbType::Object)
                }
                _ => false,
            };
            if !is_compatible {
                return Err(Error::invalid_input_source(
                    format!(
                        "JSON path '{path}' expected {target_type:?}, but batch row {index} has JSON type {actual_type:?}"
                    )
                    .into(),
                ));
            }
        }
        Ok(())
    }

    fn convert_batch_by_type(
        batch: RecordBatch,
        output_schema: Arc<Schema>,
        passthrough_indices: &[usize],
        target_type: &DataType,
        path: &str,
    ) -> Result<RecordBatch> {
        let json_result_column = batch
            .column_by_name("json_result")
            .ok_or_else(|| Error::invalid_input_source("Missing json_result column".into()))?;

        let struct_array = json_result_column
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| Error::invalid_input_source("json_result is not a struct".into()))?;

        let value_array = struct_array
            .column_by_name("value")
            .ok_or_else(|| Error::invalid_input_source("Missing value column in struct".into()))?;

        let binary_array = value_array
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .ok_or_else(|| Error::invalid_input_source("value is not LargeBinary".into()))?;
        let type_array = struct_array
            .column_by_name("type_tag")
            .ok_or_else(|| Error::invalid_input_source("Missing type_tag column in struct".into()))?
            .as_any()
            .downcast_ref::<UInt8Array>()
            .ok_or_else(|| Error::invalid_input_source("type_tag is not UInt8".into()))?;

        Self::validate_json_types(binary_array, type_array, target_type, path)?;
        let is_null = |index| {
            binary_array.is_null(index)
                || (!type_array.is_null(index)
                    && type_array.value(index) == JsonbType::Null.as_u8())
        };

        let converted_array: Arc<dyn Array> = match target_type {
            DataType::Boolean => {
                let mut builder =
                    arrow_array::builder::BooleanBuilder::with_capacity(binary_array.len());
                for i in 0..binary_array.len() {
                    if is_null(i) {
                        builder.append_null();
                    } else {
                        let raw_jsonb = lance_jsonb::RawJsonb::new(binary_array.value(i));
                        let value = lance_jsonb::from_raw_jsonb::<bool>(&raw_jsonb).map_err(|error| {
                            Error::invalid_input_source(
                                format!(
                                    "Failed to convert JSON path '{path}' at batch row {i} to Boolean: {error}"
                                )
                                .into(),
                            )
                        })?;
                        builder.append_value(value);
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::Int64 => {
                let mut builder =
                    arrow_array::builder::Int64Builder::with_capacity(binary_array.len());
                for i in 0..binary_array.len() {
                    if is_null(i) {
                        builder.append_null();
                    } else {
                        let raw_jsonb = lance_jsonb::RawJsonb::new(binary_array.value(i));
                        let value = lance_jsonb::from_raw_jsonb::<i64>(&raw_jsonb).map_err(|error| {
                            Error::invalid_input_source(
                                format!(
                                    "Failed to convert JSON path '{path}' at batch row {i} to Int64: {error}"
                                )
                                .into(),
                            )
                        })?;
                        builder.append_value(value);
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::Float64 => {
                let mut builder =
                    arrow_array::builder::Float64Builder::with_capacity(binary_array.len());
                for i in 0..binary_array.len() {
                    if is_null(i) {
                        builder.append_null();
                    } else {
                        let raw_jsonb = lance_jsonb::RawJsonb::new(binary_array.value(i));
                        let value = lance_jsonb::from_raw_jsonb::<f64>(&raw_jsonb).map_err(|error| {
                            Error::invalid_input_source(
                                format!(
                                    "Failed to convert JSON path '{path}' at batch row {i} to Float64: {error}"
                                )
                                .into(),
                            )
                        })?;
                        builder.append_value(value);
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::Utf8 => {
                let mut builder =
                    arrow_array::builder::StringBuilder::with_capacity(binary_array.len(), 1024);
                for i in 0..binary_array.len() {
                    if is_null(i) {
                        builder.append_null();
                    } else {
                        let raw_jsonb = lance_jsonb::RawJsonb::new(binary_array.value(i));
                        let value =
                            lance_jsonb::from_raw_jsonb::<String>(&raw_jsonb).map_err(|error| {
                                Error::invalid_input_source(
                                    format!(
                                        "Failed to convert JSON path '{path}' at batch row {i} to Utf8: {error}"
                                    )
                                    .into(),
                                )
                            })?;
                        builder.append_value(value);
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter(
                (0..binary_array.len()).map(|i| (!is_null(i)).then(|| binary_array.value(i))),
            )),
            _ => {
                return Err(Error::invalid_input_source(
                    format!("Unsupported JSON index target type: {target_type:?}").into(),
                ));
            }
        };

        let mut columns = Vec::with_capacity(output_schema.fields().len());
        columns.push(converted_array);
        columns.extend(
            passthrough_indices
                .iter()
                .map(|column_idx| batch.column(*column_idx).clone()),
        );
        Ok(RecordBatch::try_new(output_schema, columns)?)
    }

    /// Convert extracted JSON values one batch at a time to the target's trained type.
    fn convert_stream_by_type(
        data: SendableRecordBatchStream,
        target_type: DataType,
        path: String,
    ) -> Result<SendableRecordBatchStream> {
        let input_schema = data.schema();
        let passthrough_indices = input_schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(column_idx, field)| (field.name() != "json_result").then_some(column_idx))
            .collect::<Vec<_>>();
        let output_schema = Arc::new(Schema::new(
            std::iter::once(Field::new(VALUE_COLUMN_NAME, target_type.clone(), true))
                .chain(
                    passthrough_indices
                        .iter()
                        .map(|column_idx| input_schema.field(*column_idx).clone()),
                )
                .collect::<Vec<_>>(),
        ));
        let stream_schema = output_schema.clone();
        let is_constrained_cgroup =
            lance_core::memory::constrained_cgroup_limit_bytes(cgroup_memory_limit_bytes())
                .is_some();
        let converted = data.map(move |batch_result| {
            let batch = batch_result?;
            let out = Self::convert_batch_by_type(
                batch,
                output_schema.clone(),
                &passthrough_indices,
                &target_type,
                &path,
            )
            .map_err(DataFusionError::from)?;
            if is_constrained_cgroup && out.get_array_memory_size() >= 1024 * 1024 {
                lance_core::memory::trim_glibc_heap();
            }
            Ok(out)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            stream_schema,
            converted,
        )))
    }

    /// Sort a value stream and its row-location columns ascending by value.
    ///
    /// Target index types that require `TrainingOrdering::Values` (e.g. btree, whose
    /// per-page min/max stats are taken from the first/last row of each page) need this
    /// as the only sort in the JSON training path: `JsonTrainingRequest` requests
    /// unordered input from the scanner, since the scanner can only sort on the raw
    /// JSON column, not on the value at `path`.
    async fn sort_stream_by_value_with_pool(
        data: SendableRecordBatchStream,
        memory_pool: Option<Arc<dyn MemoryPool>>,
    ) -> Result<SendableRecordBatchStream> {
        let explicit_pool = memory_pool
            .as_deref()
            .and_then(pool_limit_bytes)
            .map(|limit| limit as u64)
            .or_else(|| {
                std::env::var("LANCE_MEM_POOL_SIZE")
                    .ok()
                    .and_then(|bytes| bytes.parse::<u64>().ok())
            });
        let (plan, options) =
            Self::sort_by_value_plan(data, cgroup_memory_limit_bytes(), explicit_pool)?;
        if let Some(pool) = memory_pool {
            execute_plan_with_pool(plan, options, pool)
        } else {
            execute_plan(plan, options)
        }
    }

    /// Build the plan [`Self::sort_stream_by_value`] executes, given the process
    /// memory limit and the pool size `LANCE_MEM_POOL_SIZE` sets explicitly, if any.
    fn sort_by_value_plan(
        data: SendableRecordBatchStream,
        memory_limit: Option<u64>,
        explicit_pool: Option<u64>,
    ) -> Result<(Arc<dyn ExecutionPlan>, LanceExecutionOptions)> {
        let mut options = LanceExecutionOptions {
            use_spilling: true,
            mem_pool_size: explicit_pool,
            ..Default::default()
        };
        let is_constrained = memory_limit
            .and_then(|l| lance_core::memory::constrained_cgroup_limit_bytes(Some(l)))
            .is_some();
        if options.use_spilling()
            && let Some(capped) =
                resolve_scalar_pool_bytes(memory_limit, explicit_pool, options.mem_pool_size())
        {
            options.mem_pool_size = Some(capped);
        }
        let mut input: Arc<dyn datafusion_physical_plan::ExecutionPlan> =
            Arc::new(OneShotExec::new(data));
        if options.use_spilling() && (is_constrained || explicit_pool.is_some()) {
            let effective_pool = options.mem_pool_size();
            let max_input_bytes =
                usize::try_from((effective_pool / 6).clamp(1, 16 << 20)).unwrap_or(16 << 20);
            input = Arc::new(HardCapBatchSizeExec::new(input, max_input_bytes));
            if is_constrained {
                options.batch_size =
                    Some((effective_pool / (256 * 1024)).clamp(128, 8192) as usize);
            }
        }
        let value_idx = input.schema().index_of(VALUE_COLUMN_NAME)?;
        let sort_expr = PhysicalSortExpr {
            expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_idx)),
            options: SortOptions {
                descending: false,
                nulls_first: true,
            },
        };
        let plan = Arc::new(SortExec::new([sort_expr].into(), input));
        Ok((plan, options))
    }

    async fn wrap_loaded_target(
        json_details: crate::pb::JsonIndexDetails,
        target_plugin_name: &str,
        target_index: Arc<dyn ScalarIndex>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let mut index = JsonIndex::new(target_index, json_details.path)
            .with_target_data_type(json_details.target_data_type);
        // Only fallback or unrecoverable types need all-null detection. Learned
        // types, including unknown future variants, survive maintenance unchanged.
        if matches!(
            JsonTargetDataType::try_from(index.target_data_type_to_record()),
            Ok(JsonTargetDataType::Unspecified | JsonTargetDataType::Utf8)
        ) {
            index.is_target_all_null = index.target_index.is_all_null().await?;
        }
        index.target_plugin_name = Some(target_plugin_name.to_string());
        Ok(Arc::new(index))
    }
}

#[async_trait]
impl BasicTrainer for JsonIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        if JsonEncoding::of_field(field).is_none()
            && !matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
        {
            return Err(Error::invalid_input_source(
                "A JSON index can only be created on a JSON, Binary or LargeBinary field.".into(),
            ));
        }

        let params = serde_json::from_str::<JsonIndexParameters>(params)?;
        if params.target_data_type == Some(JsonIndexTargetType::LargeBinary) {
            return Err(Error::invalid_input(format!(
                "Cannot create a JSON index for JSON path '{}' with target data type LargeBinary (arrays or objects); only scalar values are supported",
                params.path
            )));
        }
        // Initial builds infer the type from the data. Derived rebuild parameters
        // carry the learned type so every new segment uses the same target schema.
        let target_type = params
            .target_data_type
            .map(DataType::from)
            .unwrap_or(DataType::Utf8);
        let registry = self.registry()?;
        let target_plugin = registry.get_plugin_by_name(&params.target_index_type)?;
        if target_plugin.name().eq_ignore_ascii_case("inverted") {
            return Err(Error::not_supported(format!(
                "JSON-path indexes do not support target index type '{}'; create an INVERTED index directly on the JSON column instead",
                params.target_index_type
            )));
        }
        let target_trainer = target_plugin.basic_trainer().ok_or_else(|| {
            Error::invalid_input_source(
                format!("The '{}' index type does not support basic training, please refer to the index's documentation for more details on how to create this index.", params.target_index_type).into(),
            )
        })?;
        let target_request = target_trainer.new_training_request(
            params.target_index_parameters.as_deref().unwrap_or("{}"),
            &Field::new("", target_type, true),
        )?;

        Ok(Box::new(JsonTrainingRequest::new(params, target_request)))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("json trainer")?;
        let request = (request as Box<dyn std::any::Any>)
            .downcast::<JsonTrainingRequest>()
            .unwrap();
        let path = request.parameters.path.clone();
        let memory_pool = request
            .memory_pool
            .clone()
            .unwrap_or_else(default_scalar_memory_pool);

        let (data_stream, target_type) =
            if let Some(target_data_type) = request.parameters.target_data_type {
                (
                    Self::extract_json(data, path.clone())?,
                    DataType::from(target_data_type),
                )
            } else {
                progress
                    .stage_start("infer_json_type", None, "rows")
                    .await?;
                let max_temp_directory_size =
                    LanceExecutionOptions::default().max_temp_directory_size();
                let runtime = runtime_env_with_memory_pool(
                    Arc::clone(&memory_pool),
                    Some(max_temp_directory_size),
                )?;
                let stream = Self::extract_json(data, path.clone())?;
                let extracted =
                    Self::infer_json_type(stream, &path, JSON_TYPE_INFERENCE_MEMORY_LIMIT, runtime)
                        .await?;
                progress.stage_complete("infer_json_type").await?;
                extracted
            };

        // Captured before `target_type` is consumed below. Recorded even when it
        // was inferred from the data, so a later rebuild reproduces this type
        // instead of inferring its own.
        let recorded_target_data_type = JsonIndexTargetType::try_from(&target_type)?.to_pb() as i32;

        // Initial builds use the inferred type; rebuilds use the learned target
        // type carried in the derived parameters.
        let converted_stream =
            Self::convert_stream_by_type(data_stream, target_type.clone(), path.clone())?;

        // `JsonTrainingRequest::criteria()` asked the scanner for unordered input (see
        // its constructor), since the scanner can only sort on the raw JSON column, not
        // on the value at `path`. If the target index needs value-ordered input, this is
        // the one place that sort happens: on the extracted value, after extraction.
        //
        // Deliberately `request.target_request.criteria()` here, not `request.criteria()`:
        // the latter is `JsonTrainingRequest`'s own criteria, which is always `None` (that's
        // what asked the scanner for unordered input above) and would never take this branch.
        let converted_stream = if request.target_request.criteria().ordering
            == TrainingOrdering::Values
        {
            Self::sort_stream_by_value_with_pool(converted_stream, Some(Arc::clone(&memory_pool)))
                .await?
        } else {
            converted_stream
        };

        let registry = self.registry()?;
        let target_plugin = registry.get_plugin_by_name(&request.parameters.target_index_type)?;

        let target_trainer = target_plugin.basic_trainer().ok_or_else(|| {
            Error::invalid_input_source(
                format!("The '{}' index type does not support basic training, please refer to the index's documentation for more details on how to create this index.", request.parameters.target_index_type).into(),
            )
        })?;
        let mut target_request = target_trainer.new_training_request(
            request
                .parameters
                .target_index_parameters
                .as_deref()
                .unwrap_or("{}"),
            &Field::new("", target_type, true),
        )?;
        target_request.set_memory_pool(memory_pool);

        let target_index = target_trainer
            .train_index(
                converted_stream,
                index_store,
                target_request,
                fragment_ids,
                progress,
            )
            .await?;

        // BTree, Bitmap, and LabelList's `BasicTrainer::train_index` always reports the
        // current (address-domain) version: that generic path has no dataset awareness
        // to tell whether a row id and a row address coincide. Unlike the plain-index
        // path, which `build_scalar_index` in the `lance` crate downgrades itself when
        // the dataset lacks stable row ids, a JSON-wrapped target is relabeled the same
        // way by `relabel_as_row_id_domain`, called from that same spot. So this reports
        // the target's natural (address-domain) version here, and lets that caller
        // decide whether to downgrade it.
        let index_version =
            json_index_version_for_target(&target_index.index_details, target_index.index_version);

        let index_details = crate::pb::JsonIndexDetails {
            path,
            target_details: Some(target_index.index_details),
            target_data_type: recorded_target_data_type,
            target_index_version: Some(target_index.index_version),
        };
        Ok(CreatedIndex {
            index_details: prost_types::Any::from_msg(&index_details)?,
            index_version,
            files: target_index.files,
        })
    }
}

/// The [`QueryDomain`] one JSON segment declares, normalized so that a type
/// recorded in its details and the same type recovered from its target produce
/// the same identity.
///
/// The identity holds every input to what a query means at `path`: the path
/// itself, the target's kind and configuration (its serialized details), and
/// both versions that decide how its keys and row addresses are read.
/// `target_data_type` is deliberately not part of it: whether this build read
/// the type from the details or recovered it from the target changes what
/// licenses the answer, not what the answer is.
fn canonical_query_target(
    target: &prost_types::Any,
    registry: &IndexPluginRegistry,
) -> Option<prost_types::Any> {
    let name = registry.canonical_details_type_name(&target.type_url)?;
    let value = if IndexDetailsType::from_url(&target.type_url) == Some(IndexDetailsType::Json) {
        let mut wrapper = crate::pb::JsonIndexDetails::decode(target.value.as_slice()).ok()?;
        if !JsonQueryParser::path_matches_typed_accessor(&wrapper.path) {
            return None;
        }
        let inner = wrapper.target_details.as_ref()?;
        wrapper.target_index_version = Some(wrapper.effective_target_version(inner));
        wrapper.target_details = Some(canonical_query_target(inner, registry)?);
        wrapper.encode_to_vec()
    } else {
        target.value.clone()
    };
    Some(prost_types::Any {
        type_url: name.to_string(),
        value,
    })
}

fn query_domain(
    details: &crate::pb::JsonIndexDetails,
    target_details: &prost_types::Any,
    registry: &IndexPluginRegistry,
    index_version: u32,
    data_type: DataType,
) -> Option<QueryDomain> {
    let target_index_version = details.effective_target_version(target_details);
    let normalized = crate::pb::JsonIndexDetails {
        path: details.path.clone(),
        target_details: Some(canonical_query_target(target_details, registry)?),
        target_data_type: crate::pb::JsonTargetDataType::Unspecified as i32,
        target_index_version: Some(target_index_version),
    };
    let mut identity = normalized.encode_to_vec();
    identity.extend_from_slice(&index_version.to_le_bytes());
    Some(QueryDomain {
        data_type,
        identity: Some(identity),
    })
}

#[async_trait]
impl ScalarIndexPlugin for JsonIndexPlugin {
    fn can_remap(&self, details: &prost_types::Any) -> Result<bool> {
        let details = match crate::pb::JsonIndexDetails::decode(details.value.as_slice()) {
            Ok(details) => details,
            Err(error) => {
                log::warn!(
                    "Cannot determine whether a JSON index supports remapping because its \
                     details cannot be decoded: {error}"
                );
                return Ok(false);
            }
        };
        let Some(target_details) = details.target_details.as_ref() else {
            log::warn!(
                "Cannot determine whether a JSON index supports remapping because its details \
                 are missing target_details"
            );
            return Ok(false);
        };
        let registry = self.registry()?;
        let target_plugin = match registry.get_plugin_by_details(target_details) {
            Ok(plugin) => plugin,
            Err(error) => {
                log::warn!(
                    "Cannot determine whether a JSON index supports remapping because its \
                     target plugin cannot be found: {error}"
                );
                return Ok(false);
            }
        };
        match target_plugin.can_remap(target_details) {
            Ok(can_remap) => Ok(can_remap),
            Err(error) => {
                log::warn!(
                    "Cannot determine whether a JSON index supports remapping because its \
                     target plugin cannot answer: {error}"
                );
                Ok(false)
            }
        }
    }

    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Json"
    }

    fn provides_exact_answer(&self) -> bool {
        // It answers equality on the value at a path, not on the whole
        // document, which is what a merge-insert join on the column asks for.
        // No target plugin changes that, so the target's own answer is not
        // consulted.
        false
    }

    fn attach_registry(&self, registry: Arc<IndexPluginRegistry>) {
        let mut reg_ref = self.registry.lock().unwrap();
        *reg_ref = Some(registry);
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        index_details: &prost_types::Any,
    ) -> Option<u32> {
        // The files are the target index's, so its minor version counts too.
        let target = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())
            .ok()
            .and_then(|details| {
                let target = details.target_details?;
                let registry = self.registry().ok()?;
                let plugin = registry.get_plugin_by_details(&target).ok()?;
                let target_version = details.target_index_version.unwrap_or(plugin.version());
                Some(plugin.current_minor_version(target_version, &target))
            });
        match target {
            // The target type no longer writes its version.
            Some(None) => None,
            Some(Some(target)) => Some(JSON_MINOR_VERSION + target),
            None => Some(JSON_MINOR_VERSION),
        }
    }

    fn version(&self) -> u32 {
        JSON_INDEX_VERSION
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(JSON_ROW_ADDR_DOMAIN_VERSION)
    }

    fn supports_staged_v0_translation(&self) -> bool {
        false
    }

    fn new_query_parser(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        // Planning reaches this before it has any other chance to notice that the
        // details are unusable, and `new_query_parser` has no error channel, so a
        // malformed wrapper, a missing target or a target this build has no reader
        // for all mean "no parser" here. The planner then leaves the predicate to
        // the scan, which evaluates it without the index.
        let registry = self.registry().ok()?;
        let json_details =
            crate::pb::JsonIndexDetails::decode(index_details.value.as_slice()).ok()?;
        let (target_details, target_plugin) = json_details.resolve_target(&registry).ok()??;
        let target_parser =
            json_details.target_query_parser(index_name, target_details, target_plugin)?;
        // A recorded type is what licenses answering a typed accessor. `Unspecified`
        // does not: planning asks `recover_query_domain` to read it from the target
        // instead, so this parser is not used. An unrecognized value is not
        // recoverable and stays on the scan.
        let recorded_target_type = JsonIndexTargetType::from_pb(json_details.target_data_type)?;
        Some(Box::new(
            JsonQueryParser::new(json_details.path.clone(), target_parser)
                .with_recorded_target_type(Some(DataType::from(recorded_target_type))),
        ) as Box<dyn ScalarQueryParser>)
    }

    fn recorded_query_domain(
        &self,
        index_details: &prost_types::Any,
        index_version: u32,
    ) -> Option<QueryDomain> {
        let json_details =
            crate::pb::JsonIndexDetails::decode(index_details.value.as_slice()).ok()?;
        let registry = self.registry().ok()?;
        let (target_details, _) = json_details.resolve_target(&registry).ok()??;
        json_details.recorded_domain(target_details, &registry, index_version)
    }

    fn query_domain_recovery_support(&self, index_details: &prost_types::Any) -> Option<bool> {
        let Ok(json_details) = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())
        else {
            return Some(false);
        };
        let Ok(registry) = self.registry() else {
            return Some(false);
        };
        let Ok(Some((target, plugin))) = json_details.resolve_target(&registry) else {
            return Some(false);
        };
        json_details.target_recovery_support(target, plugin)
    }

    async fn recover_query_domain(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
        index_version: u32,
        index_store: Arc<dyn IndexStore>,
    ) -> Result<Option<(Box<dyn ScalarQueryParser>, QueryDomain)>> {
        let json_details = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())?;
        // Only the value that means "written before the field existed" licenses a
        // lookup. Any other number this build does not know was written by a newer
        // build, whose meaning must not be read out of the target's files; see
        // `JSON_TARGET_DATA_TYPE_UNSPECIFIED`.
        if json_details.target_data_type != crate::pb::JsonTargetDataType::Unspecified as i32 {
            return Ok(None);
        }
        let registry = self.registry()?;
        let Some((target_details, target_plugin)) = json_details.resolve_target(&registry)? else {
            return Ok(None);
        };
        if json_details.target_recovery_support(target_details, target_plugin) == Some(false) {
            return Ok(None);
        }
        // The target's own persisted version is in `target_index_version`, with the
        // same fallback `load_index` uses for targets written before that field
        // existed. `index_version` in the identity is the wrapper's own version.
        let target_index_version = json_details.effective_target_version(target_details);
        let (target_parser, target_data_type) = match target_plugin
            .recover_query_domain(
                index_name.clone(),
                target_details,
                target_index_version,
                index_store.clone(),
            )
            .await?
        {
            Some((parser, domain)) => (parser, domain.data_type),
            // NGram stores trigrams, never the type of the values they were built
            // from, so its own recovery cannot answer. This wrapper is the only
            // writer of its target: it decodes a JSON string to `Utf8` and hands
            // that to the trainer, and NGram's trainer accepts only `Utf8` or
            // `LargeUtf8`, so `Utf8` is the only domain it can have trained here.
            // Opening the postings file keeps an unreadable target on the scan
            // path, as for the targets whose schema answers directly.
            None if target_plugin.name().eq_ignore_ascii_case("ngram") => {
                index_store
                    .open_index_file(crate::scalar::ngram::POSTINGS_FILENAME)
                    .await?;
                let Some(parser) =
                    target_plugin.new_query_parser(index_name.clone(), target_details)
                else {
                    return Ok(None);
                };
                (parser, DataType::Utf8)
            }
            None => return Ok(None),
        };
        // The target was trained on a type no typed accessor reads (an array or
        // object it stored as binary), so this wrapper answers no accessor.
        let Ok(known) = JsonIndexTargetType::try_from(&target_data_type) else {
            return Ok(None);
        };
        if known == JsonIndexTargetType::LargeBinary {
            return Ok(None);
        }
        let data_type = DataType::from(known);
        if known == JsonIndexTargetType::Float64
            && !JsonQueryParser::path_matches_typed_accessor(&json_details.path)
        {
            return Ok(None);
        }
        let parser = JsonQueryParser::new(json_details.path.clone(), target_parser)
            .with_recorded_target_type(Some(data_type.clone()));
        Ok(query_domain(
            &json_details,
            target_details,
            &registry,
            index_version,
            data_type,
        )
        .map(|domain| (Box::new(parser) as Box<dyn ScalarQueryParser>, domain)))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        _index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let registry = self.registry()?;
        let json_details = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())?;
        let (target_details, target_plugin) = json_details
            .resolve_target(&registry)
            .map_err(|error| {
                Error::index(format!("JSON index path '{}': {error}", json_details.path))
            })?
            .ok_or_else(|| {
                let target = json_details.target_details.as_ref();
                Error::not_supported(format!(
                    "JSON index path '{}' has no reader for target '{}' at version {:?}",
                    json_details.path,
                    target.map_or("", |target| target.type_url.as_str()),
                    target.map(|target| json_details.effective_target_version(target)),
                ))
            })?;
        let target_index_version = json_details.effective_target_version(target_details);
        let target_plugin_name = target_plugin.name().to_string();

        let target_index = target_plugin
            .load_index(
                index_store,
                target_details,
                target_index_version,
                frag_reuse_index,
                &cache.with_key_prefix("json_target"),
            )
            .await?;
        Self::wrap_loaded_target(json_details, &target_plugin_name, target_index).await
    }

    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        _index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        if remapping.is_some() {
            check_batch_remapping_entry()?;
        }
        let registry = self.registry()?;
        let json_details = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())?;
        let (target_details, target_plugin) = json_details
            .resolve_target(&registry)
            .map_err(|error| {
                Error::index(format!("JSON index path '{}': {error}", json_details.path))
            })?
            .ok_or_else(|| {
                let target = json_details.target_details.as_ref();
                Error::not_supported(format!(
                    "JSON index path '{}' has no reader for target '{}' at version {:?}",
                    json_details.path,
                    target.map_or("", |target| target.type_url.as_str()),
                    target.map(|target| json_details.effective_target_version(target)),
                ))
            })?;
        if IndexDetailsType::from_url(&target_details.type_url) == Some(IndexDetailsType::Json) {
            return Err(Error::not_supported(format!(
                "JSON index path '{}' wraps a nested JSON index, which does not support asynchronous row-ID remapping",
                json_details.path
            )));
        }
        let target_index_version = json_details.effective_target_version(target_details);
        let target_plugin_name = target_plugin.name().to_string();
        let target_index = target_plugin
            .load_index_with_remapping(
                index_store,
                target_details,
                target_index_version,
                remapping,
                &cache.with_key_prefix("json_target"),
            )
            .await?;
        Self::wrap_loaded_target(json_details, &target_plugin_name, target_index).await
    }

    fn cache_snapshot(&self, index: &dyn ScalarIndex) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let state = JsonIndexState::from_index(index)?;
        let json = index
            .as_any()
            .downcast_ref::<JsonIndex>()
            .ok_or_else(|| Error::internal("JSON cache received a non-JSON index"))?;
        let registry = self.registry()?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        Ok(plugin
            .cache_snapshot(json.target_index.as_ref())?
            .map(|target_snapshot| state.wrap(target_snapshot)))
    }

    fn rebind_with_remapping(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        check_batch_remapping_entry()?;
        let state = JsonIndexState::from_index(index)?;
        if state.target_plugin_name.eq_ignore_ascii_case("json") {
            return Err(Error::not_supported(
                "Nested JSON indices do not support asynchronous row-ID remapping",
            ));
        }
        let json = index
            .as_any()
            .downcast_ref::<JsonIndex>()
            .ok_or_else(|| Error::internal("JSON cache received a non-JSON index"))?;
        let registry = self.registry()?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        Ok(plugin
            .rebind_with_remapping(json.target_index.as_ref(), index_store, remapping)?
            .map(|target| state.wrap(target)))
    }

    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        check_batch_remapping_entry()?;
        let state = JsonIndexState::from_index(index)?;
        if state.target_plugin_name.eq_ignore_ascii_case("json") {
            return Err(Error::not_supported(
                "Nested JSON indices do not support asynchronous row-ID remapping",
            ));
        }
        let json = index
            .as_any()
            .downcast_ref::<JsonIndex>()
            .ok_or_else(|| Error::internal("JSON cache received a non-JSON index"))?;
        let registry = self.registry()?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        Ok(plugin
            .rebind_with_remapping_and_cache(
                json.target_index.as_ref(),
                index_store,
                remapping,
                &cache.with_key_prefix("json_target"),
            )?
            .map(|target| state.wrap(target)))
    }

    async fn get_from_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(state) = cache.get_with_key(&JsonIndexStateKey).await else {
            return Ok(None);
        };
        let registry = self.registry()?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        Ok(plugin
            .get_from_cache(
                index_store,
                frag_reuse_index,
                &cache.with_key_prefix("json_target"),
            )
            .await?
            .map(|target| state.wrap(target)))
    }

    async fn put_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        cache: &LanceCache,
        index: Arc<dyn ScalarIndex>,
    ) -> Result<()> {
        let state = JsonIndexState::from_index(index.as_ref())?;
        let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
        let registry = self.registry()?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        plugin
            .put_in_cache(
                index_store,
                &cache.with_key_prefix("json_target"),
                json.target_index.clone(),
            )
            .await?;
        cache
            .insert_with_key(&JsonIndexStateKey, Arc::new(state))
            .await;
        Ok(())
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let registry = self.registry()?;
        let target_cache = cache.with_key_prefix("json_target");
        let mut pending_load = Some(load);
        let mut loaded = None;
        let state = cache
            .get_or_insert_with_key(JsonIndexStateKey, || async {
                let index = pending_load.take().expect_ok()?.await?;
                let state = JsonIndexState::from_index(index.as_ref())?;
                let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
                // Populate the target before publishing wrapper metadata so concurrent
                // cold callers do not start a second target load in the gap.
                registry
                    .get_plugin_by_name(&state.target_plugin_name)?
                    .put_in_cache(
                        index_store.clone(),
                        &target_cache,
                        json.target_index.clone(),
                    )
                    .await?;
                loaded = Some(index);
                Ok(state)
            })
            .await?;
        let plugin = registry.get_plugin_by_name(&state.target_plugin_name)?;
        let target_load: ScalarIndexLoad = Box::pin(async move {
            let index = match loaded {
                Some(index) => index,
                None => pending_load.take().expect_ok()?.await?,
            };
            Ok(index
                .as_any()
                .downcast_ref::<JsonIndex>()
                .expect_ok()?
                .target_index
                .clone())
        });
        let target = plugin
            .get_or_insert_in_cache(index_store, frag_reuse_index, &target_cache, target_load)
            .await?;
        Ok(state.wrap(target))
    }

    fn details_as_json(&self, details: &prost_types::Any) -> Result<serde_json::Value> {
        let registry = self.registry()?;
        let json_details = crate::pb::JsonIndexDetails::decode(details.value.as_slice())?;
        let (target, plugin) = json_details
            .resolve_target(&registry)?
            .ok_or_else(|| Error::not_supported("JSON index target reader is unavailable"))?;
        Ok(json_details.render_details(plugin.details_as_json(target)?))
    }

    async fn load_statistics(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
    ) -> Result<Option<serde_json::Value>> {
        let registry = self.registry()?;
        let json_details = crate::pb::JsonIndexDetails::decode(index_details.value.as_slice())?;
        let Some((target_details, target_plugin)) = json_details.resolve_target(&registry)? else {
            return Ok(None);
        };
        target_plugin
            .load_statistics(index_store, target_details)
            .await
    }
}

impl crate::pb::JsonIndexDetails {
    // Typed accessors read one literal key. json_extract can also read a chain
    // of object keys and individual array positions. Keep paths with filters,
    // arithmetic, multiple matches, or unpaired high-surrogate escape sequences
    // whose decoding changed off the index: older writers used different
    // JSONPath evaluation rules for those expressions.
    fn path_allows_query(&self, target: &prost_types::Any) -> bool {
        use lance_jsonb::jsonpath::{ArrayIndex, Path, has_unpaired_surrogate_escape_ambiguity};

        if has_unpaired_surrogate_escape_ambiguity(self.path.as_bytes()) {
            return false;
        }
        if JsonQueryParser::path_matches_typed_accessor(&self.path) {
            return true;
        }
        let supports_equality = matches!(
            IndexDetailsType::from_url(&target.type_url),
            Some(
                IndexDetailsType::BTree
                    | IndexDetailsType::Bitmap
                    | IndexDetailsType::BloomFilter
                    | IndexDetailsType::ZoneMap
            )
        );
        let decodable = matches!(
            JsonTargetDataType::try_from(self.target_data_type),
            Ok(JsonTargetDataType::Unspecified
                | JsonTargetDataType::Utf8
                | JsonTargetDataType::Int64
                | JsonTargetDataType::Boolean)
        );
        supports_equality
            && decodable
            && lance_arrow::json::parse_json_path(&self.path).is_ok_and(|path| {
                path.paths.iter().all(|step| match step {
                    Path::Root | Path::DotField(_) | Path::ObjectField(_) | Path::ColonField(_) => {
                        true
                    }
                    Path::ArrayIndices(indices) => {
                        matches!(indices.as_slice(), [ArrayIndex::Index(_)])
                    }
                    _ => false,
                })
            })
    }

    /// Whether the recorded value type permits a typed query or legacy type recovery.
    pub fn target_data_type_allows_query(&self) -> bool {
        matches!(
            JsonTargetDataType::try_from(self.target_data_type),
            Ok(JsonTargetDataType::Unspecified
                | JsonTargetDataType::Boolean
                | JsonTargetDataType::Int64
                | JsonTargetDataType::Float64
                | JsonTargetDataType::Utf8)
        )
    }

    /// Whether a resolved target has a scalar filter parser or supports
    /// recovering the wrapper's omitted value type, without opening index files.
    pub fn target_allows_query(
        &self,
        index_name: &str,
        target: &prost_types::Any,
        plugin: &dyn ScalarIndexPlugin,
    ) -> bool {
        if self.target_data_type == JsonTargetDataType::Unspecified as i32 {
            self.target_recovery_support(target, plugin) == Some(true)
        } else {
            self.target_query_parser(index_name.to_string(), target, plugin)
                .is_some()
        }
    }

    fn target_query_parser(
        &self,
        index_name: String,
        target: &prost_types::Any,
        plugin: &dyn ScalarIndexPlugin,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        // Legacy JSON-wrapped inverted indices are readable but were never routable.
        if !self.path_allows_query(target)
            || !self.target_data_type_allows_query()
            || self.target_data_type == JsonTargetDataType::Unspecified as i32
            || plugin.name().eq_ignore_ascii_case("inverted")
        {
            return None;
        }
        plugin.new_query_parser(index_name, target)
    }

    fn target_recovery_support(
        &self,
        target: &prost_types::Any,
        plugin: &dyn ScalarIndexPlugin,
    ) -> Option<bool> {
        if !self.path_allows_query(target)
            || self.target_data_type != JsonTargetDataType::Unspecified as i32
            || plugin.name().eq_ignore_ascii_case("inverted")
        {
            return Some(false);
        }
        if plugin.name().eq_ignore_ascii_case("ngram") {
            return Some(true);
        }
        plugin.query_domain_recovery_support(target)
    }

    /// The target version used by readers, including the row-ID format for
    /// targets written before the wrapper recorded a version.
    pub fn effective_target_version(&self, target: &prost_types::Any) -> u32 {
        self.target_index_version
            .or_else(|| legacy_target_index_version(target))
            .unwrap_or(0)
    }

    /// Arrow type explicitly recorded by this wrapper.
    pub fn recorded_target_data_type(&self) -> Option<DataType> {
        JsonIndexTargetType::from_pb(self.target_data_type).map(Into::into)
    }

    /// The query domain this wrapper proves from recorded metadata for its resolved target.
    /// An omitted type needs recovery unless the training contract fixes the type.
    pub fn recorded_domain(
        &self,
        target: &prost_types::Any,
        registry: &IndexPluginRegistry,
        index_version: u32,
    ) -> Option<QueryDomain> {
        if !self.path_allows_query(target) || !self.target_data_type_allows_query() {
            return None;
        }
        let data_type = match JsonIndexTargetType::from_pb(self.target_data_type) {
            Some(target_type) => target_type.into(),
            None if IndexDetailsType::from_url(&target.type_url)
                == Some(IndexDetailsType::NGram) =>
            {
                DataType::Utf8
            }
            None => return None,
        };
        query_domain(self, target, registry, index_version, data_type)
    }

    /// Resolve the recorded target against this registry and its supported versions.
    /// Returns `None` when the recorded target has no compatible reader.
    pub fn resolve_target<'a>(
        &'a self,
        registry: &'a IndexPluginRegistry,
    ) -> Result<Option<(&'a prost_types::Any, &'a dyn ScalarIndexPlugin)>> {
        let target = self
            .target_details
            .as_ref()
            .ok_or_else(|| Error::index("JSON index details are missing target_details"))?;
        if !registry.supports_details(target) {
            return Ok(None);
        }
        let plugin = registry.get_plugin_by_details(target)?;
        Ok((self.effective_target_version(target) <= plugin.version()).then_some((target, plugin)))
    }

    /// Render the wrapper and its decoded target settings for display.
    pub fn render_details(&self, target_details_json: serde_json::Value) -> serde_json::Value {
        let json_details = self;
        let mut details_json = serde_json::json!({
            "path": json_details.path,
            "target_details": target_details_json,
        });
        // Omitted rather than reported as null when the index records no type,
        // so the details of an index built before the field existed read the
        // same as they always have. An unrecognized value keeps its raw number
        // in the string, so the field's JSON type does not depend on the writer.
        if json_details.target_data_type != crate::pb::JsonTargetDataType::Unspecified as i32 {
            let reported = JsonIndexTargetType::from_pb(json_details.target_data_type)
                .map(|target_type| target_type.as_json_name().to_string())
                .unwrap_or_else(|| format!("unknown({})", json_details.target_data_type));
            details_json["target_data_type"] = serde_json::json!(reported);
        }
        details_json
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::bitmap::{BitmapIndex, BitmapIndexPlugin};
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::lookup_test_util::lookup_pairs;
    use arrow_array::types::UInt64Type;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, cast::AsArray, record_batch};
    use arrow_schema::{DataType, Field, Schema};
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_core::{ROW_ADDR, ROW_ID, utils::address::RowAddress};
    use lance_io::storage::Storage;
    use rstest::rstest;
    use std::ops::Bound;
    use std::sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Debug, Clone)]
    struct RequestStore {
        inner: Arc<dyn IndexStore>,
        opens: Arc<std::sync::atomic::AtomicUsize>,
        reads: Arc<std::sync::atomic::AtomicUsize>,
        denied: Arc<std::sync::atomic::AtomicBool>,
    }

    impl RequestStore {
        fn new(inner: Arc<dyn IndexStore>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                opens: Arc::default(),
                reads: Arc::default(),
                denied: Arc::default(),
            })
        }
    }

    impl DeepSizeOf for RequestStore {
        fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
            0
        }
    }

    struct RequestReader {
        inner: Arc<dyn crate::scalar::IndexReader>,
        reads: Arc<std::sync::atomic::AtomicUsize>,
        denied: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl crate::scalar::IndexReader for RequestReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            if self.denied.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::not_supported("request binding is unavailable"));
            }
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_range(
            &self,
            range: std::ops::Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            if self.denied.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::not_supported("request binding is unavailable"));
            }
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.read_range(range, projection).await
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }
    }

    #[async_trait]
    impl IndexStore for RequestStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
            other
                .as_any()
                .downcast_ref::<Self>()
                .is_some_and(|other| Arc::ptr_eq(&self.opens, &other.opens))
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<Schema>,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn crate::scalar::IndexReader>> {
            if self.denied.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::not_supported("request binding is unavailable"));
            }
            self.opens
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Arc::new(RequestReader {
                inner: self.inner.open_index_file(name).await?,
                reads: self.reads.clone(),
                denied: self.denied.clone(),
            }))
        }

        fn with_io_priority(&self, _: u64) -> Arc<dyn IndexStore> {
            self.clone_arc()
        }

        fn with_io_buffer_size(&self, _: u64) -> Arc<dyn IndexStore> {
            self.clone_arc()
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest: &dyn IndexStore,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest).await
        }

        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[rstest]
    #[case::btree("btree")]
    #[case::ngram("ngram")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_cache_request_rotation(#[case] target: &str) {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (store, _dir) = local_json_index_store();
        let created = train_json_index(
            store.clone(),
            target,
            TrainingOrdering::None,
            "v",
            &[r#"{"v":"bravo"}"#, r#"{"v":null}"#, r#"{"v":"alpha"}"#],
        )
        .await;
        let a = RequestStore::new(store.clone());
        let b = RequestStore::new(store);
        let weak_a = Arc::downgrade(&a);
        let weak_b = Arc::downgrade(&b);
        let cache = LanceCache::with_capacity(1024 * 1024);
        let loads = AtomicUsize::new(0);
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let query: Arc<dyn AnyQuery> = if target == "btree" {
            Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                "bravo".into(),
            ))))
        } else {
            Arc::new(TextQuery::StringContains("bravo".into()))
        };

        for (iteration, request) in [&a, &a, &b, &a].into_iter().enumerate() {
            let index = plugin
                .get_or_insert_in_cache(
                    request.clone(),
                    None,
                    &cache,
                    Box::pin(async {
                        loads.fetch_add(1, Ordering::Relaxed);
                        plugin
                            .load_index(
                                request.clone(),
                                &created.index_details,
                                created.index_version,
                                None,
                                &cache,
                            )
                            .await
                    }),
                )
                .await
                .unwrap();
            let reads_after_open =
                a.reads.load(Ordering::Relaxed) + b.reads.load(Ordering::Relaxed);
            assert_eq!(
                reads_after_open,
                usize::from(iteration == 0),
                "target metadata must only be read once for {target}, iteration {iteration}"
            );
            let result = index
                .search(
                    &JsonQuery::new(query.clone(), "v".into()),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let selected = RowAddrTreeMap::from_iter([0]);
            assert_eq!(
                result,
                if target == "btree" {
                    SearchResult::exact(selected).with_nulls(RowAddrTreeMap::from_iter([1]))
                } else {
                    SearchResult::at_most(selected)
                }
            );
            // Search pages/postings add reads; isolate target metadata loads.
            a.reads.store(0, Ordering::Relaxed);
            b.reads.store(0, Ordering::Relaxed);
        }
        assert_eq!(
            loads.load(Ordering::Relaxed),
            1,
            "A-A-B-A target loads for {target}"
        );
        drop(a);
        drop(b);
        assert!(weak_a.upgrade().is_none(), "cache retains request A");
        assert!(weak_b.upgrade().is_none(), "cache retains request B");
    }

    #[rstest]
    #[case::btree("btree")]
    #[case::ngram("ngram")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_cache_concurrent_cold_open(#[case] target: &str) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (store, _dir) = local_json_index_store();
        let created = train_json_index(
            store.clone(),
            target,
            TrainingOrdering::None,
            "v",
            &[r#"{"v":"alpha"}"#],
        )
        .await;
        let requests = [RequestStore::new(store.clone()), RequestStore::new(store)];
        let cache = LanceCache::with_capacity(1024 * 1024);
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let loads = AtomicUsize::new(0);
        let indices = futures::future::join_all(requests.iter().map(|request| {
            plugin.get_or_insert_in_cache(
                request.clone(),
                None,
                &cache,
                Box::pin(async {
                    loads.fetch_add(1, Ordering::Relaxed);
                    tokio::task::yield_now().await;
                    plugin
                        .load_index(
                            request.clone(),
                            &created.index_details,
                            created.index_version,
                            None,
                            &cache,
                        )
                        .await
                }),
            )
        }))
        .await;
        for index in indices {
            index.unwrap();
        }
        assert_eq!(loads.load(Ordering::Relaxed), 1);

        cache.clear().await;
        assert!(
            plugin
                .get_from_cache(requests[0].clone(), None, &cache)
                .await
                .unwrap()
                .is_none()
        );
        let no_cache = LanceCache::no_cache();
        for _ in 0..2 {
            plugin
                .get_or_insert_in_cache(
                    requests[0].clone(),
                    None,
                    &no_cache,
                    Box::pin(async {
                        loads.fetch_add(1, Ordering::Relaxed);
                        plugin
                            .load_index(
                                requests[0].clone(),
                                &created.index_details,
                                created.index_version,
                                None,
                                &no_cache,
                            )
                            .await
                    }),
                )
                .await
                .unwrap();
        }
        assert_eq!(loads.load(Ordering::Relaxed), 3);
        let tiny_cache = LanceCache::with_capacity(1);
        for _ in 0..2 {
            plugin
                .get_or_insert_in_cache(
                    requests[0].clone(),
                    None,
                    &tiny_cache,
                    Box::pin(async {
                        loads.fetch_add(1, Ordering::Relaxed);
                        plugin
                            .load_index(
                                requests[0].clone(),
                                &created.index_details,
                                created.index_version,
                                None,
                                &tiny_cache,
                            )
                            .await
                    }),
                )
                .await
                .unwrap();
            // Moka applies weighted eviction asynchronously. The public size
            // query runs its pending maintenance before reporting residency.
            assert_eq!(tiny_cache.size_bytes().await, 0);
        }
        assert_eq!(loads.load(Ordering::Relaxed), 5);
    }

    #[rstest]
    #[case::btree("btree")]
    #[case::ngram("ngram")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_cached_state_uses_current_readers(#[case] target: &str) {
        use crate::metrics::NoOpMetricsCollector;
        use std::sync::atomic::Ordering;

        let (store, _dir) = local_json_index_store();
        let created = train_json_index(
            store.clone(),
            target,
            TrainingOrdering::None,
            "v",
            &[r#"{"v":"alpha"}"#],
        )
        .await;
        let a = RequestStore::new(store.clone());
        let b = RequestStore::new(store);
        let cache = LanceCache::with_capacity(1024 * 1024);
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let index = plugin
            .load_index(
                a.clone(),
                &created.index_details,
                created.index_version,
                None,
                &cache,
            )
            .await
            .unwrap();
        plugin
            .put_in_cache(a.clone(), &cache, index.clone())
            .await
            .unwrap();
        a.denied.store(true, Ordering::Relaxed);
        a.reads.store(0, Ordering::Relaxed);
        let remapper = Arc::new(crate::scalar::lookup_test_util::CompactedToFragmentOne {
            deleted: Default::default(),
        });
        let weak_remapper = Arc::downgrade(&remapper);
        let rebound = plugin
            .get_from_cache(b.clone(), Some(remapper.clone()), &cache)
            .await
            .unwrap()
            .unwrap();
        let query: Arc<dyn AnyQuery> = if target == "btree" {
            Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                "alpha".into(),
            ))))
        } else {
            Arc::new(TextQuery::StringContains("alpha".into()))
        };
        let result = rebound
            .search(
                &JsonQuery::new(query.clone(), "v".into()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(
            result.row_addrs().selected_rows(),
            &lance_select::RowAddrTreeMap::from_iter([1u64 << 32])
        );
        assert!(b.opens.load(Ordering::Relaxed) > 0);
        assert!(b.reads.load(Ordering::Relaxed) > 0);
        assert_eq!(a.reads.load(Ordering::Relaxed), 0);
        drop(rebound);
        drop(remapper);
        assert!(
            weak_remapper.upgrade().is_none(),
            "cache retains request remapper"
        );
        cache.clear().await;
        plugin
            .put_in_cache(a.clone(), &cache, index.clone())
            .await
            .unwrap();
        b.denied.store(true, Ordering::Relaxed);
        let error = match plugin.get_from_cache(b.clone(), None, &cache).await {
            Err(error) => error,
            Ok(Some(index)) => index
                .search(&JsonQuery::new(query, "v".into()), &NoOpMetricsCollector)
                .await
                .unwrap_err(),
            Ok(None) => panic!("target state was just cached"),
        };
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(error.to_string().contains("request binding is unavailable"));
        drop(index);
        let weak_a = Arc::downgrade(&a);
        drop(a);
        assert!(weak_a.upgrade().is_none());
    }

    #[rstest]
    #[case::bare_key("name", true)]
    #[case::unicode_key("名字", true)]
    #[case::root_prefixed("$.name", false)]
    #[case::nested("name.first", false)]
    #[case::jsonpath_array_index("$[0]", false)]
    #[case::accessor_array_index("0", false)]
    fn test_path_matches_typed_accessor(#[case] path: &str, #[case] expected: bool) {
        assert_eq!(JsonQueryParser::path_matches_typed_accessor(path), expected);
    }

    /// The recheck filter of a JSON-wrapped query must evaluate the value at the
    /// indexed path: every reference to the raw column in the target query's
    /// expression becomes the typed accessor the original predicate used.
    #[rstest]
    #[case::ngram_contains(
        Arc::new(TextQuery::StringContains("bravo".to_string())),
        "tag",
        "contains(json_get_string(json, Utf8(\"tag\")), Utf8(\"bravo\"))"
    )]
    #[case::bloom_equals(
        Arc::new(BloomFilterQuery::Equals(ScalarValue::Int64(Some(7)))),
        "count",
        "json_get_int(json, Utf8(\"count\")) = Int64(7)"
    )]
    #[case::is_null(
        Arc::new(BloomFilterQuery::IsNull()),
        "tag",
        "json_get_string(json, Utf8(\"tag\")) IS NULL"
    )]
    #[case::float32_equals(
        Arc::new(SargableQuery::Equals(ScalarValue::Float32(Some(1.5)))),
        "score",
        "json_get_float(json, Utf8(\"score\")) = Float32(1.5)"
    )]
    #[case::int32_equals(
        Arc::new(SargableQuery::Equals(ScalarValue::Int32(Some(7)))),
        "count",
        "json_get_int(json, Utf8(\"count\")) = Int32(7)"
    )]
    #[case::bool_equals(
        Arc::new(SargableQuery::Equals(ScalarValue::Boolean(Some(true)))),
        "flag",
        "json_get_bool(json, Utf8(\"flag\")) = Boolean(true)"
    )]
    #[case::large_utf8_prefix(
        Arc::new(SargableQuery::LikePrefix(ScalarValue::LargeUtf8(Some("ab".to_string())))),
        "tag",
        "json_get_string(json, Utf8(\"tag\")) LIKE LargeUtf8(\"ab%\")"
    )]
    #[case::range(
        Arc::new(SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int64(Some(3))),
            Bound::Included(ScalarValue::Int64(Some(5))),
        )),
        "count",
        "json_get_int(json, Utf8(\"count\")) > Int64(3) \
         AND json_get_int(json, Utf8(\"count\")) <= Int64(5)"
    )]
    fn test_json_query_to_expr_substitutes_typed_accessor(
        #[case] target: Arc<dyn AnyQuery>,
        #[case] path: &str,
        #[case] expected: &str,
    ) {
        let query = JsonQuery::new(target, path.to_string());
        assert_eq!(query.to_expr("json".to_string()).to_string(), expected);
    }

    /// Lookup keys are values of the indexed path, in the target index's
    /// type, and are answered by the target index, in its row domain.
    #[rstest]
    #[case::row_addresses(true)]
    #[case::row_ids(false)]
    #[tokio::test]
    async fn test_json_lookup_forwards_to_target(#[case] results_are_row_addresses: bool) {
        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let batch =
            record_batch!(("value", Int64, [1, 1, 2]), (ROW_ADDR, UInt64, [0, 2, 1])).unwrap();
        let schema = batch.schema();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::once(async move { Ok(batch) }),
        ));
        BitmapIndexPlugin::train_bitmap_index(stream, store.as_ref())
            .await
            .unwrap();
        let target = BitmapIndex::load(
            store,
            None,
            &LanceCache::no_cache(),
            results_are_row_addresses,
        )
        .await
        .unwrap();
        let index = JsonIndex::new(target, "x".to_string());
        assert_eq!(index.results_are_row_addresses(), results_are_row_addresses);

        let keys: ArrayRef = Arc::new(Int64Array::from(vec![1, 3]));
        assert_eq!(lookup_pairs(&index, keys).await, vec![(0, 0), (0, 2)]);
    }

    #[test]
    fn test_json_index_rejects_inverted_target() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let trainer = plugin.basic_trainer().unwrap();
        let error = trainer
            .new_training_request(
                r#"{"target_index_type":"inverted","path":"$.title"}"#,
                &Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true),
            )
            .err()
            .expect("an inverted target should be rejected");

        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error
                .to_string()
                .contains("JSON-path indexes do not support target index type 'inverted'"),
            "{error}"
        );
    }

    #[test]
    fn test_json_index_rejects_large_binary_target() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let error = plugin
            .basic_trainer()
            .unwrap()
            .new_training_request(
                r#"{"target_index_type":"btree","target_data_type":"LargeBinary","path":"$.v"}"#,
                &Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true),
            )
            .err()
            .expect("a LargeBinary target should be rejected");

        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("JSON path '$.v'"), "{message}");
        assert!(message.contains("LargeBinary"), "{message}");
        assert!(message.contains("only scalar values"), "{message}");
    }

    #[rstest]
    #[case::array(r#"{"v": [1, 2]}"#, JsonbType::Array)]
    #[case::empty_array(r#"{"v": []}"#, JsonbType::Array)]
    #[case::null_array_items(r#"{"v": [null, null]}"#, JsonbType::Array)]
    #[case::object(r#"{"v": {"a": 1}}"#, JsonbType::Object)]
    #[case::empty_object(r#"{"v": {}}"#, JsonbType::Object)]
    #[case::null_object_value(r#"{"v": {"a": null}}"#, JsonbType::Object)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_index_rejects_non_scalar_path(
        #[case] json_doc: &str,
        #[case] json_type: JsonbType,
    ) {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let trainer = plugin.basic_trainer().unwrap();
        let request = trainer
            .new_training_request(
                r#"{"target_index_type":"btree","path":"$.v"}"#,
                &Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true),
            )
            .unwrap();

        // Inference must skip null and missing values, including an all-null batch.
        let null_batch = json_update_batch(&[r#"{"v": null}"#, r#"{}"#], vec![0, 1]);
        let value_batch = json_update_batch(&[json_doc], vec![2]);
        let data = Box::pin(RecordBatchStreamAdapter::new(
            null_batch.schema(),
            futures::stream::iter([Ok(null_batch), Ok(value_batch)]),
        )) as SendableRecordBatchStream;
        let (store, _tmpdir) = local_json_index_store();
        let error = trainer
            .train_index(
                data,
                store.as_ref(),
                request,
                None,
                crate::progress::noop_progress(),
            )
            .await
            .err()
            .expect("an array or object path should be rejected");

        assert!(matches!(error, Error::InvalidInput { .. }));
        let message = error.to_string();
        assert!(message.contains("JSON path '$.v'"), "{message}");
        assert!(
            message.contains(&format!("JSON type {json_type:?}")),
            "{message}"
        );
        assert!(message.contains("only scalar values"), "{message}");
    }

    #[test]
    fn test_json_wrapped_target_type() {
        assert_eq!(
            json_wrapped_target_type(r#"{"target_index_type":"btree","path":"x"}"#),
            Some("btree".to_string())
        );
        // Case is preserved here; callers that care compare case-insensitively.
        assert_eq!(
            json_wrapped_target_type(r#"{"target_index_type":"BTREE","path":"x"}"#),
            Some("BTREE".to_string())
        );
        assert_eq!(json_wrapped_target_type("not json"), None);
        assert_eq!(json_wrapped_target_type(r#"{"path":"x"}"#), None);
    }

    #[rstest]
    #[case::btree(
        prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap(),
        true
    )]
    #[case::zonemap(
        prost_types::Any::from_msg(&crate::pbold::ZoneMapIndexDetails::default()).unwrap(),
        false
    )]
    fn test_json_can_remap_delegates_to_target(
        #[case] target_details: prost_types::Any,
        #[case] expected: bool,
    ) {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "$.value".to_string(),
            target_details: Some(target_details),
            ..Default::default()
        })
        .unwrap();

        assert_eq!(plugin.can_remap(&details).unwrap(), expected);
    }

    #[rstest]
    #[case::missing_target(None)]
    #[case::unknown_target(
        Some(prost_types::Any {
            type_url: "type.googleapis.com/example.UnknownIndexDetails".to_string(),
            value: Vec::new(),
        })
    )]
    fn test_json_can_remap_defaults_to_false_for_invalid_target(
        #[case] target_details: Option<prost_types::Any>,
    ) {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "$.value".to_string(),
            target_details,
            ..Default::default()
        })
        .unwrap();

        assert!(!plugin.can_remap(&details).unwrap());
    }

    #[test]
    fn test_json_can_remap_defaults_to_false_for_malformed_details() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let details = prost_types::Any {
            type_url: String::new(),
            value: b"not a json index".to_vec(),
        };

        assert!(!plugin.can_remap(&details).unwrap());
    }

    /// A segment that recorded its type and one whose type the planner can
    /// recover from the same target produce the same identity; a different
    /// path, target kind or version does not. The identity is what lets the
    /// planner compare a name's segments without knowing about JSON.
    #[test]
    fn test_json_query_domain_identity_normalizes_representation_not_semantics() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let target_details =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();
        let details = |path: &str, target_index_version: Option<u32>| {
            let target_details = target_details.clone();
            prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
                path: path.to_string(),
                target_details: Some(target_details),
                target_data_type: crate::pb::JsonTargetDataType::Utf8 as i32,
                target_index_version,
            })
            .unwrap()
        };

        let recorded = plugin
            .recorded_query_domain(&details("p", Some(0)), 0)
            .unwrap();
        let legacy_no_version = plugin
            .recorded_query_domain(&details("p", None), 0)
            .unwrap();
        assert_eq!(
            recorded, legacy_no_version,
            "an absent target version falls back to the one the build used"
        );

        let wrap_target = |target| {
            prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
                path: "outer".into(),
                target_details: Some(target),
                target_data_type: crate::pb::JsonTargetDataType::Utf8 as i32,
                target_index_version: Some(0),
            })
            .unwrap()
        };
        let nested = plugin
            .recorded_query_domain(&wrap_target(details("p", Some(0))), 0)
            .unwrap();
        let mut inner =
            crate::pb::JsonIndexDetails::decode(details("p", None).value.as_slice()).unwrap();
        inner.target_details.as_mut().unwrap().type_url =
            "https://types.example/LANCE.INDEX.PB.btreeindexdetails".into();
        let inner = prost_types::Any::from_msg(&inner).unwrap();
        assert_eq!(
            Some(nested),
            plugin.recorded_query_domain(&wrap_target(inner), 0),
        );

        let other_path = plugin
            .recorded_query_domain(&details("q", Some(0)), 0)
            .unwrap();
        assert_ne!(
            recorded, other_path,
            "different JSON paths answer different values"
        );

        let other_target_version = plugin
            .recorded_query_domain(&details("p", Some(1)), 0)
            .unwrap();
        assert_ne!(
            recorded, other_target_version,
            "the target's version decides how its keys are read"
        );

        let other_wrapper_version = plugin
            .recorded_query_domain(&details("p", Some(0)), 1)
            .unwrap();
        assert_ne!(
            recorded, other_wrapper_version,
            "the wrapper's version decides its row domain"
        );

        let zone_map_details = prost_types::Any::from_msg(&crate::pbold::ZoneMapIndexDetails {
            rows_per_zone: Some(128),
            use_seeds: Some(false),
            has_null_bitmap: Some(false),
        })
        .unwrap();
        let other_target_kind = plugin
            .recorded_query_domain(
                &prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
                    path: "p".to_string(),
                    target_details: Some(zone_map_details),
                    target_data_type: crate::pb::JsonTargetDataType::Utf8 as i32,
                    target_index_version: Some(0),
                })
                .unwrap(),
                0,
            )
            .unwrap();
        assert_ne!(
            recorded, other_target_kind,
            "different target kinds answer a predicate differently"
        );
    }

    #[test]
    fn test_json_query_rejects_ambiguous_unpaired_surrogate_paths() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let target_details =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();
        let make_details = |path: &str, target_data_type: crate::pb::JsonTargetDataType| {
            prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
                path: path.to_string(),
                target_details: Some(target_details.clone()),
                target_data_type: target_data_type as i32,
                target_index_version: Some(0),
            })
            .unwrap()
        };

        for ambiguous in [
            r#"$."\uD800\u0041""#,
            r#"$.\uD800\u0041"#,
            r#"\uD800\u0041"#,
            r#"$["\uD800\u0041"]"#,
            r#"$:"\uD800\u0041""#,
            r#"$."\u{D800}\u{41}""#,
            r#"$."\uD800\uD834\uDD1E""#,
        ] {
            let typed = make_details(ambiguous, crate::pb::JsonTargetDataType::Int64);
            assert!(
                plugin
                    .new_query_parser("json_idx".to_string(), &typed)
                    .is_none(),
                "expected no query parser for ambiguous path {ambiguous}"
            );
            assert!(
                plugin.recorded_query_domain(&typed, 0).is_none(),
                "expected no query domain for ambiguous path {ambiguous}"
            );
            let legacy = make_details(ambiguous, crate::pb::JsonTargetDataType::Unspecified);
            assert_eq!(
                plugin.query_domain_recovery_support(&legacy),
                Some(false),
                "expected recovery blocked for ambiguous path {ambiguous}"
            );
        }

        for unambiguous in [
            r#"$."\uD800A""#,
            r#"$."\uD834\uDD1E""#,
            r#"$."\\uD800\u0041""#,
            r#"$."\uD800\uD800""#,
        ] {
            let typed = make_details(unambiguous, crate::pb::JsonTargetDataType::Int64);
            assert!(
                plugin
                    .new_query_parser("json_idx".to_string(), &typed)
                    .is_some(),
                "expected query parser for unambiguous path {unambiguous}"
            );
            assert!(
                plugin.recorded_query_domain(&typed, 0).is_some(),
                "expected query domain for unambiguous path {unambiguous}"
            );
            let legacy = make_details(unambiguous, crate::pb::JsonTargetDataType::Unspecified);
            assert_eq!(
                plugin.query_domain_recovery_support(&legacy),
                Some(true),
                "expected recovery allowed for unambiguous path {unambiguous}"
            );
        }
    }

    #[test]
    fn test_json_query_parser_forwards_target_details() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let target_details = prost_types::Any::from_msg(&crate::pbold::ZoneMapIndexDetails {
            rows_per_zone: Some(128),
            use_seeds: Some(false),
            has_null_bitmap: Some(true),
        })
        .unwrap();
        let index_details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "value".to_string(),
            target_details: Some(target_details),
            target_data_type: crate::pb::JsonTargetDataType::Utf8 as i32,
            target_index_version: None,
        })
        .unwrap();

        let parser = plugin
            .new_query_parser("json_value".to_string(), &index_details)
            .expect("zone map target should provide a query parser");
        let expression = parser
            .visit_is_null("doc")
            .expect("zone map target should parse IS NULL");
        let Some(ScalarIndexExpr::Query(search)) = expression.scalar_query else {
            panic!("JSON parser should wrap the target index query");
        };
        assert_eq!(search.index_type, "ZoneMap");
        let query = search.query.as_any().downcast_ref::<JsonQuery>().unwrap();
        assert_eq!(query.path(), "value");
        assert!(matches!(
            query
                .target_query()
                .as_any()
                .downcast_ref::<SargableQuery>(),
            Some(SargableQuery::IsNull())
        ));
        let rebuilt = JsonQuery::new(query.target_query().clone(), query.path().to_owned());
        assert!(search.query.dyn_eq(&rebuilt));
        assert!(
            !search.needs_recheck,
            "the target's exact null-tracking detail should reach its query parser"
        );
    }

    #[test]
    fn test_json_query_parser_keeps_inverted_target_inert() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let target_details = prost_types::Any::from_msg(&crate::pbold::InvertedIndexDetails {
            base_tokenizer: Some("simple".to_string()),
            language: serde_json::to_string(&crate::scalar::inverted::Language::English).unwrap(),
            ..Default::default()
        })
        .unwrap();
        let index_details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "value".to_string(),
            target_details: Some(target_details),
            target_data_type: crate::pb::JsonTargetDataType::Unspecified as i32,
            target_index_version: None,
        })
        .unwrap();

        assert!(
            plugin
                .new_query_parser("json_value".to_string(), &index_details)
                .is_none(),
            "legacy JSON-wrapped inverted indexes must remain unroutable"
        );
    }

    fn json_inference_batch(doc: &str, row: u64) -> RecordBatch {
        let jsonb: lance_jsonb::OwnedJsonb = doc.parse().unwrap();
        record_batch!(
            (VALUE_COLUMN_NAME, LargeBinary, [jsonb.to_vec().as_slice()]),
            (ROW_ID, UInt64, [row]),
            (
                ROW_ADDR,
                UInt64,
                [u64::from(RowAddress::new_from_parts(3, row as u32))]
            )
        )
        .unwrap()
    }

    fn json_inference_source(
        batches: impl Iterator<Item = datafusion_common::Result<RecordBatch>> + Send + 'static,
    ) -> SendableRecordBatchStream {
        let schema = json_inference_batch("{}", 0).schema();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches),
        ));
        JsonIndexPlugin::extract_json(input, "$.value".to_string()).unwrap()
    }

    fn assert_inference_spill_released(runtime: &RuntimeEnv) {
        let progress = runtime.disk_manager.spilling_progress();
        assert_eq!(progress.active_files_count, 0);
        assert_eq!(progress.current_bytes, 0);
    }

    #[rstest]
    #[case::empty(None, DataType::Utf8)]
    #[case::integer(Some(r#"{"value": 30}"#), DataType::Int64)]
    #[case::boolean(Some(r#"{"value": true}"#), DataType::Boolean)]
    #[case::string(Some(r#"{"value": "Alice"}"#), DataType::Utf8)]
    #[tokio::test]
    async fn test_json_inference_without_spill(
        #[case] doc: Option<&'static str>,
        #[case] expected_type: DataType,
    ) {
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
        let source =
            json_inference_source(doc.into_iter().map(|doc| Ok(json_inference_batch(doc, 0))));
        let schema = source.schema();
        let memory_limit = if doc.is_some() {
            JSON_TYPE_INFERENCE_MEMORY_LIMIT
        } else {
            0
        };
        let (output, inferred_type) =
            JsonIndexPlugin::infer_json_type(source, "$.value", memory_limit, runtime.clone())
                .await
                .unwrap();

        assert_eq!(inferred_type, expected_type);
        assert_eq!(output.schema(), schema);
        assert!(runtime.disk_manager.temp_dir_paths().is_empty());
        assert_eq!(
            output.try_collect::<Vec<_>>().await.unwrap().len(),
            usize::from(doc.is_some()),
        );
    }

    #[rstest]
    #[case::missing_path("{}")]
    #[case::json_null(r#"{"value": null}"#)]
    #[tokio::test]
    async fn test_json_inference_spills_null_prefix(#[case] doc: &'static str) {
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
        let mut row_addresses: Vec<Weak<dyn Array>> = Vec::new();
        let source = json_inference_source((0..64).map(move |row| {
            row_addresses.retain(|address| address.strong_count() > 0);
            assert!(
                row_addresses.len() <= 8,
                "inference retained too many batches"
            );
            let batch = json_inference_batch(doc, row);
            row_addresses.push(Arc::downgrade(&batch[ROW_ADDR]));
            Ok(batch)
        }));
        let schema = source.schema();
        let (mut output, inferred_type) =
            JsonIndexPlugin::infer_json_type(source, "$.value", 2048, runtime.clone())
                .await
                .unwrap();

        assert_eq!(inferred_type, DataType::Utf8);
        assert_eq!(output.schema(), schema);
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            1
        );
        assert!(runtime.disk_manager.used_disk_space() > 0);
        let batches = output.by_ref().try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(batches.len(), 64);
        for (row, batch) in (0..64).zip(batches) {
            assert_eq!(
                batch,
                json_inference_source(std::iter::once(Ok(json_inference_batch(doc, row))))
                    .try_next()
                    .await
                    .unwrap()
                    .unwrap()
            );
        }
        assert_inference_spill_released(&runtime);
    }

    #[rstest]
    #[case::memory(64 * 1024, 0)]
    #[case::spill(2048, 1)]
    #[tokio::test]
    async fn test_json_inference_replays_prefix_before_typed_batch_and_tail(
        #[case] memory_limit: usize,
        #[case] expected_spills: usize,
    ) {
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
        let polls = Arc::new(AtomicUsize::new(0));
        let polled = polls.clone();
        let source = json_inference_source((0..19).map(move |row| {
            polled.fetch_add(1, Ordering::Relaxed);
            let doc = if row < 16 {
                "{}".to_string()
            } else {
                format!(r#"{{"value": {row}}}"#)
            };
            Ok(json_inference_batch(&doc, row))
        }));
        let (output, inferred_type) =
            JsonIndexPlugin::infer_json_type(source, "$.value", memory_limit, runtime.clone())
                .await
                .unwrap();

        assert_eq!(inferred_type, DataType::Int64);
        assert_eq!(polls.load(Ordering::Relaxed), 17);
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            expected_spills
        );
        let typed =
            JsonIndexPlugin::convert_stream_by_type(output, inferred_type, "$.value".to_string())
                .unwrap();
        let batches = typed.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(batches.len(), 19);
        for (row, batch) in (0..19).zip(batches) {
            let value = (row >= 16).then_some(row as i64);
            assert_eq!(batch.num_rows(), 1);
            assert_eq!(
                batch[VALUE_COLUMN_NAME]
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter()
                    .next(),
                Some(value),
            );
            assert_eq!(batch[ROW_ID].as_primitive::<UInt64Type>().value(0), row);
            let addr = u64::from(RowAddress::new_from_parts(3, row as u32));
            assert_eq!(batch[ROW_ADDR].as_primitive::<UInt64Type>().value(0), addr);
        }
        assert_eq!(polls.load(Ordering::Relaxed), 19);
        assert_inference_spill_released(&runtime);
    }

    #[tokio::test]
    async fn test_json_inference_dropping_replay_releases_oversize_batch_spill() {
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
        let source = json_inference_source(std::iter::once(Ok(json_inference_batch("{}", 0))));
        let (mut output, inferred_type) =
            JsonIndexPlugin::infer_json_type(source, "$.value", 1, runtime.clone())
                .await
                .unwrap();
        assert_eq!(inferred_type, DataType::Utf8);
        assert_eq!(
            runtime.disk_manager.spilling_progress().active_files_count,
            1
        );
        assert!(output.try_next().await.unwrap().is_some());
        assert!(runtime.disk_manager.used_disk_space() > 0);

        drop(output);
        assert_inference_spill_released(&runtime);
    }

    #[rstest]
    #[case::array(r#"{"value":[]}"#, "Array")]
    #[case::object(r#"{"value":{}}"#, "Object")]
    #[tokio::test]
    async fn test_json_inference_rejects_containers_after_spill(
        #[case] doc: &str,
        #[case] json_type: &str,
    ) {
        let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
        let source = json_inference_source(
            [
                Ok(json_inference_batch("{}", 0)),
                Ok(json_inference_batch(doc, 1)),
            ]
            .into_iter(),
        );
        let error = JsonIndexPlugin::infer_json_type(source, "$.value", 0, runtime.clone())
            .await
            .err()
            .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("JSON path '$.value' with JSON type {json_type}"))
        );
        assert!(!runtime.disk_manager.temp_dir_paths().is_empty());
        assert_inference_spill_released(&runtime);
    }

    #[rstest]
    #[case::input(1024 * 1024, "inference input failed")]
    #[case::quota(1, "exceeded the allowable limit")]
    #[tokio::test]
    async fn test_json_inference_spill_errors_release_file(
        #[case] quota: u64,
        #[case] expected: &str,
    ) {
        let runtime = RuntimeEnvBuilder::new()
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_max_temp_directory_size(quota),
            )
            .build_arc()
            .unwrap();
        let disk = runtime.disk_manager.clone();
        let source =
            json_inference_source(std::iter::once(Ok(json_inference_batch("{}", 0))).chain(
                std::iter::once_with(move || {
                    assert_eq!(disk.spilling_progress().active_files_count, 1);
                    assert!(disk.used_disk_space() > 0);
                    Err(DataFusionError::Execution(
                        "inference input failed".to_string(),
                    ))
                }),
            ));
        let error = JsonIndexPlugin::infer_json_type(source, "$.value", 0, runtime.clone())
            .await
            .err()
            .unwrap();
        if quota == 1 {
            assert!(matches!(error, Error::Arrow { .. }), "{error}");
        } else {
            assert!(matches!(error, Error::Execution { .. }), "{error}");
        }
        assert!(error.to_string().contains(expected), "{error}");
        assert!(!runtime.disk_manager.temp_dir_paths().is_empty());
        assert_inference_spill_released(&runtime);
    }

    #[test]
    fn test_json_inference_cancelled_append_releases_spill() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap()
            .block_on(async {
                let runtime = RuntimeEnvBuilder::new().build_arc().unwrap();
                let (started, started_rx) = tokio::sync::oneshot::channel();
                let (release, release_rx) = std::sync::mpsc::channel::<()>();
                let source = json_inference_source(
                    std::iter::once(Ok(json_inference_batch("{}", 0))).chain(std::iter::once_with(
                        move || {
                            // Hold the only blocking worker while the second append is queued.
                            tokio::task::spawn_blocking(move || {
                                started.send(()).unwrap();
                                let _ = release_rx.recv();
                            });
                            Ok(json_inference_batch("{}", 1))
                        },
                    )),
                );
                let mut inference = Box::pin(JsonIndexPlugin::infer_json_type(
                    source,
                    "$.value",
                    0,
                    runtime.clone(),
                ));
                tokio::select! {
                    biased;
                    _ = &mut inference => panic!("the second append should be queued"),
                    result = started_rx => result.unwrap(),
                }

                drop(inference);
                assert_eq!(
                    runtime.disk_manager.spilling_progress().active_files_count,
                    1
                );
                assert!(runtime.disk_manager.used_disk_space() > 0);
                release.send(()).unwrap();
                // Wait behind the cancelled build's append on the sole blocking worker.
                tokio::task::spawn_blocking(|| {}).await.unwrap();
                assert_inference_spill_released(&runtime);
            });
    }

    /// Trains a JSON-path index of `target_index_type` over `json_docs` (fed to the
    /// trainer in exactly the given order, with row ids `0..json_docs.len()`) and
    /// returns the loaded index. `store` is a caller-owned `LanceIndexStore` so the
    /// caller controls how long the backing `TempObjDir` stays alive.
    async fn train_and_load_json_index(
        store: Arc<dyn IndexStore>,
        target_index_type: &str,
        expected_ordering: TrainingOrdering,
        path: &str,
        json_docs: &[&str],
    ) -> Arc<dyn ScalarIndex> {
        let created = train_json_index(
            store.clone(),
            target_index_type,
            expected_ordering,
            path,
            json_docs,
        )
        .await;
        load_json_index(store, &created.index_details).await
    }

    /// Train a JSON index without loading it.
    async fn train_json_index(
        store: Arc<dyn IndexStore>,
        target_index_type: &str,
        expected_ordering: TrainingOrdering,
        path: &str,
        json_docs: &[&str],
    ) -> CreatedIndex {
        let json_docs = json_docs.iter().copied().map(Some).collect::<Vec<_>>();
        train_json_index_with_nulls(
            store,
            target_index_type,
            expected_ordering,
            path,
            &json_docs,
        )
        .await
    }

    /// Like [`train_json_index`], with `None` for a null document.
    async fn train_json_index_with_nulls(
        store: Arc<dyn IndexStore>,
        target_index_type: &str,
        expected_ordering: TrainingOrdering,
        path: &str,
        json_docs: &[Option<&str>],
    ) -> CreatedIndex {
        use crate::progress::noop_progress;
        use arrow_array::{LargeBinaryArray, UInt64Array};
        use futures::stream;

        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let trainer = plugin.basic_trainer().unwrap();
        let params = format!(r#"{{"target_index_type":"{target_index_type}","path":"{path}"}}"#);
        let request = trainer
            .new_training_request(
                &params,
                &Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true),
            )
            .unwrap();

        assert_eq!(request.criteria().ordering, expected_ordering);

        let jsonb: Vec<Option<Vec<u8>>> = json_docs
            .iter()
            .map(|doc| doc.map(|s| s.parse::<lance_jsonb::OwnedJsonb>().unwrap().to_vec()))
            .collect();

        let mut fields = Vec::with_capacity(3);
        fields.push(Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true));
        let mut columns = Vec::with_capacity(3);
        columns.push(Arc::new(LargeBinaryArray::from(
            jsonb.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
        )) as ArrayRef);
        if request.criteria().needs_row_ids {
            fields.push(Field::new(ROW_ID, DataType::UInt64, false));
            columns.push(Arc::new(UInt64Array::from(
                (0..json_docs.len() as u64).collect::<Vec<_>>(),
            )) as ArrayRef);
        }
        if request.criteria().needs_row_addrs {
            fields.push(Field::new(ROW_ADDR, DataType::UInt64, false));
            columns.push(Arc::new(UInt64Array::from(
                (0..json_docs.len())
                    .map(|row_idx| {
                        RowAddress::new_from_parts((row_idx / 2) as u32, (row_idx % 2) as u32)
                            .into()
                    })
                    .collect::<Vec<u64>>(),
            )) as ArrayRef);
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        )) as SendableRecordBatchStream;

        trainer
            .train_index(data, store.as_ref(), request, None, noop_progress())
            .await
            .unwrap()
    }

    fn local_json_index_store() -> (Arc<dyn IndexStore>, lance_core::utils::tempfile::TempObjDir) {
        use crate::scalar::lance_format::LanceIndexStore;
        use lance_core::utils::tempfile::TempObjDir;
        use lance_io::storage::Storage;

        let tmpdir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmpdir.clone(),
            Arc::new(LanceCache::no_cache()),
        )) as Arc<dyn IndexStore>;
        (store, tmpdir)
    }

    fn json_update_batch(json_docs: &[&str], row_addrs: Vec<u64>) -> RecordBatch {
        use arrow_array::{LargeBinaryArray, UInt64Array};

        let jsonb = json_docs
            .iter()
            .map(|json| json.parse::<lance_jsonb::OwnedJsonb>().unwrap().to_vec())
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::LargeBinary, true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeBinaryArray::from_iter_values(
                    jsonb.iter().map(Vec::as_slice),
                )),
                Arc::new(UInt64Array::from(row_addrs)),
            ],
        )
        .unwrap()
    }

    fn json_update_stream(json_docs: &[&str], row_addrs: Vec<u64>) -> SendableRecordBatchStream {
        use futures::stream;

        let batch = json_update_batch(json_docs, row_addrs);
        let schema = batch.schema();
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter([Ok(batch)]),
        ))
    }

    fn nullable_json_stream(json_docs: &[Option<&str>]) -> SendableRecordBatchStream {
        use arrow_array::LargeBinaryArray;
        use futures::stream;

        let jsonb = json_docs
            .iter()
            .map(|doc| doc.map(|json| json.parse::<lance_jsonb::OwnedJsonb>().unwrap().to_vec()))
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(vec![Field::new(
            VALUE_COLUMN_NAME,
            DataType::LargeBinary,
            true,
        )]));
        let values = LargeBinaryArray::from(jsonb.iter().map(|v| v.as_deref()).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter([Ok(batch)]),
        ))
    }

    /// A target trained on no value at the path falls back to Utf8, and only a
    /// new value of another type makes maintenance rebuild it: null-only input
    /// and further strings merge incrementally. A target that learned its type
    /// from a value never rebuilds.
    #[rstest]
    #[case::empty(&[], true)]
    #[case::missing(&[Some("{}")], true)]
    #[case::json_null(&[Some(r#"{"x":null}"#)], true)]
    #[case::null_column(&[None], true)]
    #[case::mixed_nulls(&[None, Some("{}"), Some(r#"{"x":null}"#)], true)]
    #[case::learned_utf8(&[Some(r#"{"x":"a"}"#)], false)]
    #[case::learned_int64(&[Some(r#"{"x":1}"#)], false)]
    // Spill-enabled index builds share the cached DataFusion memory pool within the
    // test process, so keep them in one resource group.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_needs_type_rebuild(
        #[case] initial_docs: &[Option<&str>],
        #[case] is_fallback: bool,
        #[values("btree", "bitmap", "zonemap", "bloomfilter")] target: &str,
    ) {
        let (store, _tmpdir) = local_json_index_store();
        let ordering = match target {
            "zonemap" | "bloomfilter" => TrainingOrdering::Addresses,
            _ => TrainingOrdering::None,
        };
        let created =
            train_json_index_with_nulls(store.clone(), target, ordering, "x", initial_docs).await;
        let index = load_json_index(store, &created.index_details).await;
        let json = index.as_any().downcast_ref::<JsonIndex>().unwrap();
        assert_eq!(json.needs_type_inference(), is_fallback);

        let cases: [(&[Option<&str>], bool); 7] = [
            (&[Some(r#"{"x":5}"#)], true),
            (&[Some(r#"{"x":1.5}"#)], true),
            (&[Some(r#"{"x":true}"#)], true),
            (&[Some(r#"{"x":"value"}"#)], false),
            (&[None, Some("{}"), Some(r#"{"x":null}"#)], false),
            // The first value decides, wherever it falls.
            (&[None, Some(r#"{"x":null}"#), Some(r#"{"x":5}"#)], true),
            (&[], false),
        ];
        for (new_docs, rebuilds_fallback) in cases {
            let rebuilds = json
                .needs_type_rebuild(nullable_json_stream(new_docs))
                .await
                .unwrap();
            assert_eq!(
                rebuilds,
                is_fallback && rebuilds_fallback,
                "{target} trained on {initial_docs:?}, appending {new_docs:?}"
            );
        }
    }

    #[rstest]
    #[case::all_null_delta(
        &[r#"{"v": 1}"#],
        &[r#"{"v": null}"#, r#"{"other": 2}"#],
        SargableQuery::IsNull(),
        vec![1, 2]
    )]
    #[case::integer_delta_for_float_index(
        &[r#"{"v": 1.5}"#],
        &[r#"{"v": 2}"#],
        SargableQuery::Equals(ScalarValue::Float64(Some(2.0))),
        vec![1]
    )]
    // Spill-enabled index builds share the cached DataFusion memory pool within the
    // test process, so keep them in one resource group.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_btree_update_uses_trained_target_type(
        #[case] initial_docs: &[&str],
        #[case] update_docs: &[&str],
        #[case] query: SargableQuery,
        #[case] expected_row_ids: Vec<u64>,
    ) {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;

        let (source_store, _source_dir) = local_json_index_store();
        let index = train_and_load_json_index(
            source_store,
            "btree",
            TrainingOrdering::None,
            "v",
            initial_docs,
        )
        .await;
        let expected_type = if matches!(&query, SargableQuery::IsNull()) {
            DataType::Int64
        } else {
            DataType::Float64
        };
        assert_eq!(index.training_data_type(), Some(expected_type));

        let (dest_store, _dest_dir) = local_json_index_store();
        let row_ids =
            (initial_docs.len() as u64..(initial_docs.len() + update_docs.len()) as u64).collect();
        let created = index
            .update(
                json_update_stream(update_docs, row_ids),
                dest_store.as_ref(),
                None,
            )
            .await
            .unwrap();

        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();
        let updated = plugin
            .load_index(
                dest_store,
                &created.index_details,
                0,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let result = updated
            .search(
                &JsonQuery::new(Arc::new(query), "v".to_string()),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(
            result,
            SearchResult::exact(RowAddrTreeMap::from_iter(expected_row_ids))
        );
    }

    /// JSON text input is indexed from the same values as stored JSONB.
    #[tokio::test]
    async fn test_json_text_input_extracts_like_jsonb() {
        use arrow_array::{Int64Array, StringArray};
        use futures::{TryStreamExt, stream};
        use lance_arrow::ARROW_EXT_NAME_KEY;
        use lance_arrow::json::ARROW_JSON_EXT_NAME;

        let docs = [r#"{"v": 1}"#, r#"{"v": 2}"#];
        let jsonb = json_update_batch(&docs, vec![0, 1]);
        let text_field = Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true).with_metadata(
            std::collections::HashMap::from([(
                ARROW_EXT_NAME_KEY.to_string(),
                ARROW_JSON_EXT_NAME.to_string(),
            )]),
        );
        let text_schema = Arc::new(Schema::new(vec![
            text_field,
            jsonb.schema().field(1).clone(),
        ]));
        let text = RecordBatch::try_new(
            text_schema.clone(),
            vec![
                Arc::new(StringArray::from(docs.to_vec())),
                jsonb.column(1).clone(),
            ],
        )
        .unwrap();

        let mut extracted = Vec::new();
        for batch in [jsonb, text] {
            let schema = batch.schema();
            let raw_stream = Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::iter([Ok(batch)]),
            )) as SendableRecordBatchStream;
            let converted = JsonIndexPlugin::convert_stream_by_type(
                JsonIndexPlugin::extract_json(raw_stream, "v".to_string()).unwrap(),
                DataType::Int64,
                "v".to_string(),
            )
            .unwrap();
            let batches = converted.try_collect::<Vec<_>>().await.unwrap();
            extracted.push(
                batches[0][VALUE_COLUMN_NAME]
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone(),
            );
        }
        assert_eq!(extracted[0], Int64Array::from(vec![1, 2]));
        assert_eq!(extracted[1], extracted[0]);
    }

    #[tokio::test]
    async fn test_json_conversion_is_streaming() {
        use arrow_array::Int64Array;
        use futures::stream;

        let first_batch = json_update_batch(&[r#"{"v": 1}"#], vec![0]);
        let schema = first_batch.schema();
        let raw_stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter([
                Ok(first_batch),
                Err(DataFusionError::Execution(
                    "second batch must not be polled for the first output".to_string(),
                )),
            ]),
        )) as SendableRecordBatchStream;

        let extracted = JsonIndexPlugin::extract_json(raw_stream, "v".to_string()).unwrap();
        let mut converted =
            JsonIndexPlugin::convert_stream_by_type(extracted, DataType::Int64, "v".to_string())
                .unwrap();

        let first = converted.next().await.unwrap().unwrap();
        let values = first[VALUE_COLUMN_NAME]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.value(0), 1);
        let error = converted.next().await.unwrap().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("second batch must not be polled")
        );
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_btree_update_reports_type_drift() {
        let (source_store, _source_dir) = local_json_index_store();
        let index = train_and_load_json_index(
            source_store,
            "btree",
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#],
        )
        .await;
        let (dest_store, _dest_dir) = local_json_index_store();
        let error = index
            .update(
                json_update_stream(&[r#"{"v": true}"#], vec![1]),
                dest_store.as_ref(),
                None,
            )
            .await
            .err()
            .expect("type drift should fail the update");
        let message = error.to_string();
        assert!(message.contains("JSON path 'v'"), "{message}");
        assert!(message.contains("expected Int64"), "{message}");
        assert!(message.contains("JSON type Boolean"), "{message}");
    }

    /// `bitmap` covers the target types that do not implement
    /// `training_data_type`, where the derived type can only come from the
    /// details.
    #[rstest]
    #[case::btree("btree", true)]
    #[case::bitmap("bitmap", false)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_derived_params_preserve_wrapper(
        #[case] target_index_type: &str,
        // Only some targets round-trip their own parameters; bitmap has none.
        #[case] expect_target_parameters: bool,
    ) {
        let (store, _tmpdir) = local_json_index_store();
        let index = train_and_load_json_index(
            store,
            target_index_type,
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#],
        )
        .await;

        let derived = index.derive_index_params().unwrap();
        assert_eq!(derived.index_type, "json");
        let raw_params = derived.params.as_deref().unwrap();
        assert!(
            raw_params.contains(r#""target_data_type":"Int64""#),
            "unexpected parameter spelling: {raw_params}"
        );
        let parameters: JsonIndexParameters = serde_json::from_str(raw_params).unwrap();
        assert_eq!(parameters.path, "v");
        assert_eq!(parameters.target_index_type, target_index_type);
        assert_eq!(
            parameters.target_index_parameters.is_some(),
            expect_target_parameters
        );
        assert_eq!(
            parameters.target_data_type,
            Some(JsonIndexTargetType::Int64)
        );
    }

    fn decode_details(details: &prost_types::Any) -> crate::pb::JsonIndexDetails {
        crate::pb::JsonIndexDetails::decode(details.value.as_slice()).unwrap()
    }

    fn decode_target_data_type(details: &prost_types::Any) -> i32 {
        decode_details(details).target_data_type
    }

    /// Rewrite `target_data_type` in `details`.
    ///
    /// With `Unspecified` this produces the details a build that predates the
    /// field would have written; with an out-of-range value, the details a build
    /// that added a variant this one does not know would have written.
    fn details_with_target_data_type(details: &prost_types::Any, value: i32) -> prost_types::Any {
        let mut decoded = decode_details(details);
        decoded.target_data_type = value;
        prost_types::Any::from_msg(&decoded).unwrap()
    }

    async fn load_json_index(
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
    ) -> Arc<dyn ScalarIndex> {
        let registry = IndexPluginRegistry::with_default_plugins();
        registry
            .get_plugin_by_name("json")
            .unwrap()
            .load_index(store, details, 0, None, &LanceCache::no_cache())
            .await
            .unwrap()
    }

    /// A fresh build records the type it trained on, including when it inferred
    /// that type from the data, and including for targets that cannot report it
    /// back afterwards. `expected_json_name` is the spelling that reaches
    /// `list_indices`, which is user-visible and so pinned per variant.
    #[rstest]
    #[case::btree_int64("btree", r#"{"v": 1}"#, crate::pb::JsonTargetDataType::Int64, "int64")]
    #[case::btree_float64(
        "btree",
        r#"{"v": 1.5}"#,
        crate::pb::JsonTargetDataType::Float64,
        "float64"
    )]
    #[case::btree_utf8("btree", r#"{"v": "a"}"#, crate::pb::JsonTargetDataType::Utf8, "utf8")]
    #[case::btree_boolean(
        "btree",
        r#"{"v": true}"#,
        crate::pb::JsonTargetDataType::Boolean,
        "boolean"
    )]
    // Nothing to read a type tag from, so inference falls back to Utf8 and the
    // build records the fallback rather than leaving the type unspecified.
    #[case::btree_absent_path(
        "btree",
        r#"{"other": 1}"#,
        crate::pb::JsonTargetDataType::Utf8,
        "utf8"
    )]
    #[case::btree_explicit_null(
        "btree",
        r#"{"v": null}"#,
        crate::pb::JsonTargetDataType::Utf8,
        "utf8"
    )]
    #[case::bitmap_utf8("bitmap", r#"{"v": "a"}"#, crate::pb::JsonTargetDataType::Utf8, "utf8")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_details_record_target_data_type(
        #[case] target_index_type: &str,
        #[case] json_doc: &str,
        #[case] expected: crate::pb::JsonTargetDataType,
        #[case] expected_json_name: &str,
    ) {
        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store,
            target_index_type,
            TrainingOrdering::None,
            "v",
            &[json_doc],
        )
        .await
        .index_details;

        let decoded = decode_details(&details);
        assert_eq!(decoded.target_data_type, expected as i32);
        assert!(
            decoded.target_index_version.is_some(),
            "a fresh build must record the target index version"
        );

        let registry = IndexPluginRegistry::with_default_plugins();
        let details_json = registry
            .get_plugin_by_name("json")
            .unwrap()
            .details_as_json(&details)
            .unwrap();
        assert_eq!(details_json["target_data_type"], expected_json_name);
    }

    /// Compaction must not drop the recorded type. `bitmap` is the case that
    /// re-deriving from the target index cannot serve.
    #[rstest]
    #[case::btree("btree")]
    #[case::bitmap("bitmap")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_details_target_data_type_survives_remap(#[case] target_index_type: &str) {
        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store.clone(),
            target_index_type,
            TrainingOrdering::None,
            "v",
            &[r#"{"v": "a"}"#, r#"{"v": "b"}"#],
        )
        .await
        .index_details;
        let index = load_json_index(store, &details).await;
        assert_eq!(
            decode_target_data_type(&details),
            crate::pb::JsonTargetDataType::Utf8 as i32
        );
        let original_target_version = decode_details(&details).target_index_version;
        assert!(original_target_version.is_some());

        let (dest_store, _dest_dir) = local_json_index_store();
        let remapped = index
            .remap(&RowAddrRemap::empty(), dest_store.as_ref())
            .await
            .unwrap();

        assert_eq!(
            decode_target_data_type(&remapped.index_details),
            crate::pb::JsonTargetDataType::Utf8 as i32
        );
        assert_eq!(
            decode_details(&remapped.index_details).target_index_version,
            original_target_version
        );
    }

    /// Details written before this field existed must keep working: the index
    /// loads, answers queries, and can still be compacted.
    #[rstest]
    #[case::btree("btree")]
    #[case::bitmap("bitmap")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_legacy_details_without_target_data_type(#[case] target_index_type: &str) {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;

        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store.clone(),
            target_index_type,
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#, r#"{"v": 2}"#],
        )
        .await
        .index_details;
        let legacy_details = details_with_target_data_type(
            &details,
            crate::pb::JsonTargetDataType::Unspecified as i32,
        );

        let index = load_json_index(store, &legacy_details).await;

        let query = JsonQuery::new(
            Arc::new(SargableQuery::Equals(ScalarValue::Int64(Some(2)))),
            "v".to_string(),
        );
        let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(
            result,
            SearchResult::exact(RowAddrTreeMap::from_iter([1u64])),
            "a legacy index must still answer queries"
        );

        let (dest_store, _dest_dir) = local_json_index_store();
        let remapped = index
            .remap(&RowAddrRemap::empty(), dest_store.as_ref())
            .await
            .unwrap();

        assert_eq!(
            decode_target_data_type(&remapped.index_details),
            JsonTargetDataType::Int64 as i32
        );

        let derived = index.derive_index_params().unwrap();
        let parameters: JsonIndexParameters =
            serde_json::from_str(derived.params.as_deref().unwrap()).unwrap();
        assert_eq!(
            parameters.target_data_type,
            Some(JsonIndexTargetType::Int64)
        );
    }

    /// A variant added after this build must survive a compaction this build
    /// performs, rather than being erased on the way through.
    #[rstest]
    #[case::with_values(r#"{"v": 1}"#)]
    #[case::all_null(r#"{"v": null}"#)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_unknown_target_data_type_survives_remap(#[case] doc: &str) {
        const FUTURE_VARIANT: i32 = 99;

        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(store.clone(), "btree", TrainingOrdering::None, "v", &[doc])
            .await
            .index_details;
        let future_details = details_with_target_data_type(&details, FUTURE_VARIANT);

        let index = load_json_index(store, &future_details).await;
        assert!(!index.update_criteria().requires_old_data);
        let (dest_store, _dest_dir) = local_json_index_store();
        let remapped = index
            .remap(&RowAddrRemap::empty(), dest_store.as_ref())
            .await
            .unwrap();

        assert_eq!(
            decode_target_data_type(&remapped.index_details),
            FUTURE_VARIANT
        );
    }

    /// `update` rewrites the details without retraining the target, so it must
    /// copy the recorded type through. An unrecognized variant is the case that
    /// distinguishes copying from re-deriving: BTree would answer `Int64` here.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_unknown_target_data_type_survives_update() {
        const FUTURE_VARIANT: i32 = 99;

        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store.clone(),
            "btree",
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#],
        )
        .await
        .index_details;
        let future_details = details_with_target_data_type(&details, FUTURE_VARIANT);

        let index = load_json_index(store, &future_details).await;
        let (dest_store, _dest_dir) = local_json_index_store();
        let updated = index
            .update(
                json_update_stream(&[r#"{"v": 2}"#], vec![1]),
                dest_store.as_ref(),
                None,
            )
            .await
            .unwrap();

        assert_eq!(
            decode_target_data_type(&updated.index_details),
            FUTURE_VARIANT
        );
        assert_eq!(
            decode_details(&updated.index_details).target_index_version,
            decode_details(&details).target_index_version
        );
    }

    /// An index built before the field existed is upgraded by an `update`,
    /// which -- unlike `remap` -- already requires the target to report the type
    /// it was trained on.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_update_records_target_data_type_for_legacy_details() {
        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store.clone(),
            "btree",
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#],
        )
        .await
        .index_details;
        let legacy_details = details_with_target_data_type(
            &details,
            crate::pb::JsonTargetDataType::Unspecified as i32,
        );

        let index = load_json_index(store, &legacy_details).await;
        let (dest_store, _dest_dir) = local_json_index_store();
        let updated = index
            .update(
                json_update_stream(&[r#"{"v": 2}"#], vec![1]),
                dest_store.as_ref(),
                None,
            )
            .await
            .unwrap();

        assert_eq!(
            decode_target_data_type(&updated.index_details),
            crate::pb::JsonTargetDataType::Int64 as i32
        );
    }

    /// `details_as_json` feeds `list_indices`, so the recorded type has to be
    /// visible there, and a legacy index's details have to read as they always
    /// have.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_details_as_json_reports_target_data_type() {
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();

        let (store, _tmpdir) = local_json_index_store();
        let details = train_json_index(
            store,
            "btree",
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#],
        )
        .await
        .index_details;

        assert_eq!(
            plugin.details_as_json(&details).unwrap(),
            serde_json::json!({
                "path": "v",
                "target_details": {},
                "target_data_type": "int64",
            })
        );

        let legacy_details = details_with_target_data_type(
            &details,
            crate::pb::JsonTargetDataType::Unspecified as i32,
        );
        assert_eq!(
            plugin.details_as_json(&legacy_details).unwrap(),
            serde_json::json!({
                "path": "v",
                "target_details": {},
            })
        );

        // A variant this build does not know is still reported, as a string so
        // that the type of the field does not depend on who wrote the index.
        let future_details = details_with_target_data_type(&details, 99);
        assert_eq!(
            plugin.details_as_json(&future_details).unwrap(),
            serde_json::json!({
                "path": "v",
                "target_details": {},
                "target_data_type": "unknown(99)",
            })
        );
    }

    /// Before `target_index_version` was recorded, `JsonIndexPlugin::load_index`
    /// passed the target plugin's current max version unconditionally, so a
    /// freshly trained JSON-wrapped Bitmap/BTree target -- whose postings are
    /// always address-valued (see `bitmap_training_criteria` and the BTree
    /// trainer's own criteria) -- would load as address-domain even though
    /// those builds only ever stored row ids through this wrapper. Details
    /// missing `target_index_version` (the legacy case `load_index`'s fallback
    /// covers) must still load the target at its row-id-domain floor version
    /// rather than the plugin's current one.
    ///
    /// LabelList shares the same floor-version handling in `load_index` but
    /// has no case here: JSON path extraction rejects array/object values
    /// outright (see `test_json_index_rejects_non_scalar_path`), so a
    /// LabelList target -- which requires a List/LargeList column -- can
    /// never actually be trained through this wrapper to exercise it.
    #[rstest]
    #[case::btree("btree")]
    #[case::bitmap("bitmap")]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_legacy_details_load_target_as_row_ids(#[case] target_index_type: &str) {
        let (store, _tmpdir) = local_json_index_store();
        let created = train_json_index(
            store.clone(),
            target_index_type,
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#, r#"{"v": 2}"#],
        )
        .await;
        let mut details = decode_details(&created.index_details);
        details.target_index_version = None;
        let legacy_details = prost_types::Any::from_msg(&details).unwrap();

        let index = load_json_index(store, &legacy_details).await;
        let json_index = index.as_any().downcast_ref::<JsonIndex>().unwrap();
        assert!(
            !json_index.target_index.results_are_row_addresses(),
            "a JSON-wrapped {target_index_type} target with no recorded target_index_version \
             must load at its row-id-domain floor version, not its plugin's current \
             (address-domain) max version"
        );
    }

    /// A freshly trained JSON segment records its target's own persisted
    /// version, and the wrapper's version carries that same domain so that
    /// `IndexMetadata::results_are_row_addrs` can classify it without decoding
    /// the nested target details.
    #[rstest]
    #[case::btree("btree", TrainingOrdering::None, &[r#"{"v": 1}"#, r#"{"v": 2}"#], true)]
    #[case::bitmap("bitmap", TrainingOrdering::None, &[r#"{"v": 1}"#, r#"{"v": 2}"#], true)]
    #[case::zonemap("zonemap", TrainingOrdering::Addresses, &[r#"{"v": 1}"#, r#"{"v": 2}"#], true)]
    #[case::ngram("ngram", TrainingOrdering::None, &[r#"{"v": "alpha"}"#, r#"{"v": "bravo"}"#], true)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_index_version_tracks_target_domain(
        #[case] target_index_type: &str,
        #[case] expected_ordering: TrainingOrdering,
        #[case] json_docs: &[&str],
        #[case] address_domain: bool,
    ) {
        let (store, _tmpdir) = local_json_index_store();
        let created = train_json_index(
            store.clone(),
            target_index_type,
            expected_ordering,
            "v",
            json_docs,
        )
        .await;

        let expected_version = if address_domain {
            JSON_ROW_ADDR_DOMAIN_VERSION
        } else {
            JSON_ROW_ID_DOMAIN_VERSION
        };
        assert_eq!(created.index_version, expected_version);
        assert!(
            decode_details(&created.index_details)
                .target_index_version
                .is_some()
        );

        let index = load_json_index(store, &created.index_details).await;
        let json_index = index.as_any().downcast_ref::<JsonIndex>().unwrap();
        assert_eq!(
            json_index.target_index.results_are_row_addresses(),
            address_domain
        );
    }

    /// Relabeling (for a dataset without stable row ids) moves both the wrapper
    /// and its target to their row-id-domain versions, and `update` keeps the
    /// relabeled segment there rather than bumping it back.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_relabel_as_row_id_domain() {
        let (store, _tmpdir) = local_json_index_store();
        let mut created = train_json_index(
            store.clone(),
            "btree",
            TrainingOrdering::None,
            "v",
            &[r#"{"v": 1}"#, r#"{"v": 2}"#],
        )
        .await;
        relabel_as_row_id_domain(&mut created).unwrap();
        assert_eq!(created.index_version, JSON_ROW_ID_DOMAIN_VERSION);
        assert_eq!(
            decode_details(&created.index_details).target_index_version,
            Some(crate::scalar::btree::BTREE_ROW_ID_DOMAIN_VERSION)
        );

        let index = load_json_index(store, &created.index_details).await;
        let json_index = index.as_any().downcast_ref::<JsonIndex>().unwrap();
        assert!(!json_index.target_index.results_are_row_addresses());

        let (dest_store, _dest_dir) = local_json_index_store();
        let updated = index
            .update(
                json_update_stream(&[r#"{"v": 3}"#], vec![2]),
                dest_store.as_ref(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(updated.index_version, JSON_ROW_ID_DOMAIN_VERSION);
        assert_eq!(
            decode_details(&updated.index_details).target_index_version,
            Some(crate::scalar::btree::BTREE_ROW_ID_DOMAIN_VERSION)
        );
    }

    #[test]
    fn test_wraps_row_addr_domain_target() {
        let json_over = |target: prost_types::Any| {
            prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
                path: "v".to_string(),
                target_details: Some(target),
                target_data_type: crate::pb::JsonTargetDataType::Unspecified as i32,
                target_index_version: None,
            })
            .unwrap()
        };
        let btree =
            prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap();
        let bitmap =
            prost_types::Any::from_msg(&crate::pbold::BitmapIndexDetails::default()).unwrap();
        let ngram =
            prost_types::Any::from_msg(&crate::pbold::NGramIndexDetails::default()).unwrap();
        let rtree = prost_types::Any::from_msg(&crate::pb::RTreeIndexDetails::default()).unwrap();
        let zonemap =
            prost_types::Any::from_msg(&crate::pbold::ZoneMapIndexDetails::default()).unwrap();

        assert!(wraps_row_addr_domain_target(&json_over(btree.clone())));
        assert!(wraps_row_addr_domain_target(&json_over(bitmap)));
        assert!(wraps_row_addr_domain_target(&json_over(zonemap)));
        // NGram and RTree also moved from row ids to row addresses, so a JSON
        // wrapper over either must be treated the same as one over BTree.
        assert!(wraps_row_addr_domain_target(&json_over(ngram)));
        assert!(wraps_row_addr_domain_target(&json_over(rtree)));
        assert!(!wraps_row_addr_domain_target(&btree));
    }

    /// Regression test for https://github.com/lance-format/lance/issues/7859.
    #[rstest]
    #[case::zonemap("zonemap", TrainingOrdering::Addresses)]
    #[case::fm("fm", TrainingOrdering::None)]
    #[tokio::test]
    async fn test_json_index_preserves_row_addresses(
        #[case] target_index_type: &str,
        #[case] expected_ordering: TrainingOrdering,
    ) {
        let (store, _tmpdir) = local_json_index_store();
        let index = train_and_load_json_index(
            store,
            target_index_type,
            expected_ordering,
            "value",
            &[
                r#"{"value": "alpha"}"#,
                r#"{"value": "bravo"}"#,
                r#"{"value": "charlie"}"#,
            ],
        )
        .await;

        assert_eq!(
            index.calculate_included_frags().await.unwrap(),
            RoaringBitmap::from_iter([0, 1])
        );
    }

    /// Regression test for https://github.com/lance-format/lance/issues/7485.
    ///
    /// A JSON-path btree index over float values returned wrong results because the
    /// btree trainer assumes its input arrives sorted by value (page min/max come from
    /// the first/last row of each page), but the value at `path` is extracted by this
    /// plugin *after* the scanner has already produced its rows, so a scan sorted on
    /// the raw JSON column does not sort the extracted value. This exercises the fix
    /// end to end: `JsonTrainingRequest::criteria()` must ask for unordered input (so
    /// the scanner does not waste time sorting on the wrong key), and `train_index` must
    /// sort the extracted value stream itself before training the target btree.
    ///
    /// Rows are fed in raw storage order (not sorted by value) to simulate what an
    /// unordered scan would produce.
    ///
    #[rstest]
    #[case::range_gt_zero(
        SargableQuery::Range(Bound::Excluded(ScalarValue::Float64(Some(0.0))), Bound::Unbounded),
        vec![0, 1]
    )]
    #[case::range_gte_page_min(
        SargableQuery::Range(Bound::Included(ScalarValue::Float64(Some(10.5))), Bound::Unbounded),
        vec![0, 1]
    )]
    #[case::equals_non_exact_float(
        SargableQuery::Equals(ScalarValue::Float64(Some(40.1))),
        vec![1]
    )]
    #[case::equals_exact_float(SargableQuery::Equals(ScalarValue::Float64(Some(10.5))), vec![0])]
    #[case::range_covers_all(
        SargableQuery::Range(Bound::Unbounded, Bound::Excluded(ScalarValue::Float64(Some(100.0)))),
        // Row 2's address is fragment 1, offset 0 (`RowAddress::new_from_parts(1, 0)`),
        // not the row index 2: `needs_row_addrs` test data is address-domain.
        vec![0, 1, 1u64 << 32]
    )]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_float_btree_index_unsorted_input(
        #[case] query: SargableQuery,
        #[case] expected: Vec<u64>,
    ) {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;

        // row0=10.5, row1=40.1, row2=-3.2: storage order does not match ascending value
        // order (-3.2, 10.5, 40.1), so a btree trained on this order without an explicit
        // value sort would record a corrupted page max of -3.2.
        let (store, _tmpdir) = local_json_index_store();
        let index = train_and_load_json_index(
            store,
            "btree",
            TrainingOrdering::None,
            "latitude",
            &[
                r#"{"latitude": 10.5}"#,
                r#"{"latitude": 40.1}"#,
                r#"{"latitude": -3.2}"#,
            ],
        )
        .await;

        let json_query = JsonQuery::new(Arc::new(query.clone()), "latitude".to_string());
        let result = index
            .search(&json_query, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(
            result,
            SearchResult::exact(RowAddrTreeMap::from_iter(expected.iter().copied())),
            "query {query:?}"
        );
    }

    /// Regression test for a null value at `path` surviving `sort_stream_by_value`.
    ///
    /// `sort_stream_by_value` sorts the extracted `(value, row_id)` stream with
    /// `nulls_first: true`. This checks that a null row's row_id stays paired with its
    /// (null) value through that sort -- if the sort ever reordered values without their
    /// row_ids, a null-valued row could be attributed to the wrong id -- and that the
    /// resulting btree still answers `IsNull` and non-null range/equality queries
    /// correctly with nulls mixed in and fed out of value order.
    ///
    /// Row 1's `path` contains an explicit JSON null. The extracted binary value still
    /// contains JSONB bytes, so conversion must use the accompanying type tag to turn it
    /// into an Arrow null before sorting and training the target index.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_json_btree_index_null_at_path() {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;

        let (store, _tmpdir) = local_json_index_store();
        let index = train_and_load_json_index(
            store,
            "btree",
            TrainingOrdering::None,
            "v",
            &[
                r#"{"v": 40.1}"#, // row 0
                r#"{"v": null}"#, // row 1
                r#"{"v": -3.2}"#, // row 2
                r#"{"v": 10.5}"#, // row 3
            ],
        )
        .await;

        let search = |query: SargableQuery| {
            let index = index.clone();
            let json_query = JsonQuery::new(Arc::new(query), "v".to_string());
            async move {
                index
                    .search(&json_query, &NoOpMetricsCollector)
                    .await
                    .unwrap()
            }
        };

        // Range/equality queries carry row 1 in `nulls` (three-valued logic: `NULL > 0`
        // is unknown, not false -- see `NullableRowAddrSet`), which is pre-existing
        // btree/framework behavior. Asserting it exactly here is exactly the property
        // this test targets: row 1's row_id must stay paired with its null value
        // through `sort_stream_by_value`, not just be excluded from `selected`.
        assert_eq!(
            search(SargableQuery::IsNull()).await,
            SearchResult::exact(RowAddrTreeMap::from_iter([1u64])),
            "IsNull"
        );
        // Row 3's address is fragment 1, offset 1 (`RowAddress::new_from_parts(1, 1)`),
        // not the row index 3: `needs_row_addrs` test data is address-domain.
        let row3_addr = (1u64 << 32) | 1;
        assert_eq!(
            search(SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
                Bound::Unbounded,
            ))
            .await,
            SearchResult::exact(RowAddrTreeMap::from_iter([0u64, row3_addr]))
                .with_nulls(RowAddrTreeMap::from_iter([1u64])),
            "> 0"
        );
        assert_eq!(
            search(SargableQuery::Equals(ScalarValue::Float64(Some(40.1)))).await,
            SearchResult::exact(RowAddrTreeMap::from_iter([0u64]))
                .with_nulls(RowAddrTreeMap::from_iter([1u64])),
            "= 40.1"
        );
        let row2_addr = 1u64 << 32;
        assert_eq!(
            search(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Float64(Some(100.0))),
            ))
            .await,
            SearchResult::exact(RowAddrTreeMap::from_iter([0u64, row2_addr, row3_addr]))
                .with_nulls(RowAddrTreeMap::from_iter([1u64])),
            "< 100 (null is neither < 100 nor >= 100)"
        );
    }

    /// Regression coverage for the non-`Values`-ordering branch in `train_index`: a
    /// JSON-path index over a target that does not need value-ordered input (ngram
    /// requires `TrainingOrdering::None`) must skip `sort_stream_by_value` entirely and
    /// still produce correct results from rows fed out of value order.
    #[tokio::test]
    async fn test_json_ngram_index_skips_value_sort() {
        use crate::metrics::NoOpMetricsCollector;
        use lance_select::RowAddrTreeMap;

        let (store, _tmpdir) = local_json_index_store();
        let index = train_and_load_json_index(
            store,
            "ngram",
            TrainingOrdering::None,
            "tag",
            &[
                r#"{"tag": "unique-charlie"}"#,
                r#"{"tag": "unique-alpha"}"#,
                r#"{"tag": "unique-bravo"}"#,
            ],
        )
        .await;

        let json_query = JsonQuery::new(
            Arc::new(TextQuery::StringContains("unique-bravo".to_string())),
            "tag".to_string(),
        );
        let result = index
            .search(&json_query, &NoOpMetricsCollector)
            .await
            .unwrap();
        // Row 2's address is fragment 1, offset 0 (`RowAddress::new_from_parts(1, 0)`),
        // not the row index 2: `needs_row_addrs` test data is address-domain.
        assert_eq!(
            result,
            SearchResult::at_most(RowAddrTreeMap::from_iter([1u64 << 32])),
        );
    }

    #[tokio::test]
    async fn test_json_sort_by_value_8x12mib_constrained_intermediate_merge() {
        use arrow_array::{StringArray, UInt64Array};
        use futures::stream;
        use lance_datafusion_exec::exec::{execute_plan_with_diagnostics, new_task_context};

        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        ]));
        let key_len = 12 * 1024 * 1024;
        let mut batches = Vec::with_capacity(8);
        for i in (0..8u64).rev() {
            let mut k = format!("jk{i:02}_");
            k.extend(std::iter::repeat_n(
                (b'a' + i as u8) as char,
                key_len - k.len(),
            ));
            batches.push(Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![Some(k)])),
                    Arc::new(UInt64Array::from(vec![5000 + i])),
                ],
            )
            .unwrap()));
        }
        let input: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(batches)));
        let (plan, options) =
            JsonIndexPlugin::sort_by_value_plan(input, Some(256 * 1024 * 1024), None).unwrap();
        let ctx = new_task_context(&options).unwrap();
        let counts = Arc::new(std::sync::Mutex::new(None));
        let report = Arc::clone(&counts);
        let sorted = execute_plan_with_diagnostics(
            plan,
            options,
            ctx,
            Arc::new(move |diag| {
                *report.lock().unwrap() = Some(diag.summary.all_counts.clone());
            }),
        )
        .unwrap();
        let out: Vec<RecordBatch> = sorted.try_collect().await.unwrap();
        let counts = counts.lock().unwrap().take().unwrap();
        assert!(
            counts.get("intermediate_merge_runs_written") > Some(&0)
                && counts.get("intermediate_merge_runs_read") > Some(&0),
            "expected an intermediate merge pass, got {counts:?}"
        );
        let got_addrs: Vec<u64> = out
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(got_addrs, (5000..5008u64).collect::<Vec<_>>());
    }

    #[derive(Debug)]
    struct TestJsonBatchRemapper {
        map: std::collections::HashMap<u64, Option<u64>>,
    }

    #[async_trait]
    impl BatchRowIdRemapper for TestJsonBatchRemapper {
        async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
            Ok(row_ids
                .iter()
                .map(|id| self.map.get(id).copied().unwrap_or(Some(*id)))
                .collect())
        }
    }

    #[tokio::test]
    async fn test_json_plugin_batch_remapping_rebind_nested_and_targets() {
        use crate::metrics::NoOpMetricsCollector;
        use crate::progress::noop_progress;
        use crate::scalar::LEGACY_TRAFFIC_ONLY;
        use crate::scalar::minhash_lsh::{
            MINHASH_LSH_INDEX_VERSION, MinHashLshIndex, MinHashLshIndexBuilder,
            MinHashLshIndexParams, SIGNATURES_FILENAME,
        };
        use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps};
        use std::collections::HashMap;

        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("json").unwrap();

        // Fail closed for details-less callers.
        assert!(!plugin.supports_batch_row_id_remapping());

        // 1. JSON over BTree, FM, and BloomFilter: load_index_with_remapping +
        //    cache_snapshot + rebind_with_remapping_and_cache + LEGACY_TRAFFIC_ONLY guard.
        for (target_type, expected_ordering, query, expects_rebind, expects_snapshot) in [
            (
                "btree",
                TrainingOrdering::None,
                JsonQuery::new(
                    Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                        "bravo".into(),
                    )))),
                    "value".into(),
                ),
                false,
                false,
            ),
            (
                "fm",
                TrainingOrdering::None,
                JsonQuery::new(
                    Arc::new(TextQuery::StringContains("bravo".into())),
                    "value".into(),
                ),
                true,
                false,
            ),
            (
                "bloomfilter",
                TrainingOrdering::Addresses,
                JsonQuery::new(
                    Arc::new(crate::scalar::BloomFilterQuery::Equals(ScalarValue::Utf8(
                        Some("bravo".into()),
                    ))),
                    "value".into(),
                ),
                true,
                true,
            ),
        ] {
            let (store, _tmpdir) = local_json_index_store();
            let docs = [
                r#"{"value": "alpha"}"#,
                r#"{"value": "bravo"}"#,
                r#"{"value": "charlie"}"#,
            ];
            let created = train_json_index(
                store.clone(),
                target_type,
                expected_ordering,
                "value",
                &docs,
            )
            .await;

            let cache = LanceCache::with_capacity(16 << 20);
            let remapper_a = Arc::new(TestJsonBatchRemapper {
                map: HashMap::from([(1u64, Some((10u64 << 32) | 7))]),
            });
            let loaded_a = plugin
                .load_index_with_remapping(
                    store.clone(),
                    &created.index_details,
                    created.index_version,
                    Some(remapper_a.clone()),
                    &cache,
                )
                .await
                .unwrap();
            let res_a = loaded_a
                .search(&query, &NoOpMetricsCollector)
                .await
                .unwrap();
            if target_type == "bloomfilter" {
                let SearchResult::AtMost(rows) = res_a else {
                    panic!("expected AtMost for bloomfilter");
                };
                assert!(rows.true_rows().contains((10u64 << 32) | 7));
            } else {
                assert_eq!(
                    res_a,
                    SearchResult::exact(RowAddrTreeMap::from_iter([(10u64 << 32) | 7])),
                    "target={target_type}"
                );
            }

            // Rebind to remapper_b reusing the same cache.
            let remapper_b = Arc::new(TestJsonBatchRemapper {
                map: HashMap::from([(1u64, Some((20u64 << 32) | 9))]),
            });
            let rebound_opt = plugin
                .rebind_with_remapping_and_cache(
                    loaded_a.as_ref(),
                    store.clone(),
                    Some(remapper_b),
                    &cache,
                )
                .unwrap();
            assert_eq!(
                rebound_opt.is_some(),
                expects_rebind,
                "target={target_type}"
            );
            if let Some(loaded_b) = rebound_opt {
                let res_b = loaded_b
                    .search(&query, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                if target_type == "bloomfilter" {
                    let SearchResult::AtMost(rows) = res_b else {
                        panic!("expected AtMost for bloomfilter");
                    };
                    assert!(rows.true_rows().contains((20u64 << 32) | 9));
                } else {
                    assert_eq!(
                        res_b,
                        SearchResult::exact(RowAddrTreeMap::from_iter([(20u64 << 32) | 9])),
                        "rebound target={target_type}"
                    );
                }

                // Snapshot + rebind_with_remapping to identity.
                let snap = plugin.cache_snapshot(loaded_b.as_ref()).unwrap();
                assert_eq!(
                    snap.is_some(),
                    expects_snapshot,
                    "snapshot target={target_type}"
                );
                let loaded_id = plugin
                    .rebind_with_remapping(loaded_b.as_ref(), store.clone(), None)
                    .unwrap()
                    .unwrap();
                let res_id = loaded_id
                    .search(&query, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                if target_type == "bloomfilter" {
                    let SearchResult::AtMost(rows) = res_id else {
                        panic!("expected AtMost for bloomfilter");
                    };
                    assert!(rows.true_rows().contains(1u64));
                } else {
                    assert_eq!(
                        res_id,
                        SearchResult::exact(RowAddrTreeMap::from_iter([1u64])),
                        "identity target={target_type}"
                    );
                }
            } else {
                assert!(plugin.cache_snapshot(loaded_a.as_ref()).unwrap().is_none());
            }

            LEGACY_TRAFFIC_ONLY
                .scope((), async {
                    assert!(
                        plugin
                            .load_index_with_remapping(
                                store.clone(),
                                &created.index_details,
                                created.index_version,
                                Some(remapper_a.clone()),
                                &LanceCache::no_cache(),
                            )
                            .await
                            .is_err()
                    );
                    assert!(
                        plugin
                            .rebind_with_remapping(loaded_a.as_ref(), store.clone(), None)
                            .is_err()
                    );
                })
                .await;
        }

        // 2. Nested JsonIndexDetails is rejected fail-closed.
        let (store, _tmpdir) = local_json_index_store();
        let inner = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "inner".into(),
            target_details: Some(
                prost_types::Any::from_msg(&crate::pbold::BTreeIndexDetails::default()).unwrap(),
            ),
            target_index_version: Some(1),
            target_data_type: 0,
        })
        .unwrap();
        let nested = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "outer".into(),
            target_details: Some(inner),
            target_index_version: Some(1),
            target_data_type: 0,
        })
        .unwrap();
        let err = plugin
            .load_index_with_remapping(
                store,
                &nested,
                JSON_ROW_ADDR_DOMAIN_VERSION,
                Some(Arc::new(TestJsonBatchRemapper {
                    map: HashMap::new(),
                })),
                &LanceCache::no_cache(),
            )
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("nested JSON"), "{err}");

        // 3. Direct target-level verification for JSON-wrapped MinHashLsh v1 (valid +
        //    declared-vs-physical v0 mismatch failing closed).
        let (mh_store, _mh_dir) = local_json_index_store();
        let mh_builder = MinHashLshIndexBuilder::try_new(MinHashLshIndexParams::default()).unwrap();
        let mh_details = mh_builder.params().details_any().unwrap();
        let mh_schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, DataType::Utf8, true),
            Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        ]));
        let mh_batch = RecordBatch::try_new(
            mh_schema.clone(),
            vec![
                Arc::new(arrow_array::StringArray::from(vec![
                    "alpha beta gamma delta epsilon zeta eta theta",
                    "one two three four five six seven eight",
                ])),
                Arc::new(arrow_array::UInt64Array::from(vec![0u64, 1u64])),
            ],
        )
        .unwrap();
        let mh_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            mh_schema,
            futures::stream::iter(vec![Ok(mh_batch)]),
        ));
        mh_builder
            .train(mh_stream, mh_store.as_ref())
            .await
            .unwrap();

        let json_mh_details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "body".into(),
            target_details: Some(mh_details),
            target_index_version: Some(MINHASH_LSH_INDEX_VERSION),
            target_data_type: crate::pb::JsonTargetDataType::Utf8 as i32,
        })
        .unwrap();
        let mh_remapper = Arc::new(TestJsonBatchRemapper {
            map: HashMap::from([(0u64, Some((5u64 << 32) | 3))]),
        });
        let loaded_json_mh = plugin
            .load_index_with_remapping(
                mh_store.clone(),
                &json_mh_details,
                JSON_ROW_ADDR_DOMAIN_VERSION,
                Some(mh_remapper),
                &LanceCache::with_capacity(16 << 20),
            )
            .await
            .unwrap();
        let json_mh = loaded_json_mh.as_any().downcast_ref::<JsonIndex>().unwrap();
        let inner_mh = json_mh
            .target_index
            .as_any()
            .downcast_ref::<MinHashLshIndex>()
            .unwrap();
        let hits = inner_mh
            .search_text(
                "alpha beta gamma delta epsilon zeta eta theta",
                1,
                &RowAddrMask::all_rows(),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert_eq!(hits[0].row_id, (5u64 << 32) | 3);

        // Rewrite target `signatures.lance` + `bands.lance` to genuine physical v0 (`_rowid`):
        // JSON declaring target_index_version=1 must fail closed with CorruptFile.
        let bands_reader = mh_store.open_index_file("bands.lance").await.unwrap();
        let mut bands_meta = bands_reader.schema().metadata.clone();
        bands_meta.insert("minhash_lsh_index_version".into(), "0".into());
        let bands_batch = bands_reader
            .read_range(0..bands_reader.num_rows(), None)
            .await
            .unwrap();
        let mut bands_writer = mh_store
            .new_index_file("bands.lance", bands_batch.schema())
            .await
            .unwrap();
        let page_table_buf = bands_meta["minhash_lsh_page_table_buffer"]
            .parse::<u32>()
            .unwrap();
        let page_table = bands_reader
            .read_global_buffer(page_table_buf)
            .await
            .unwrap();
        let new_buf = bands_writer.add_global_buffer(page_table).await.unwrap();
        bands_meta.insert("minhash_lsh_page_table_buffer".into(), new_buf.to_string());
        bands_writer.write_record_batch(bands_batch).await.unwrap();
        bands_writer.finish_with_metadata(bands_meta).await.unwrap();

        let reader = mh_store.open_index_file(SIGNATURES_FILENAME).await.unwrap();
        let mut meta = reader.schema().metadata.clone();
        meta.insert("minhash_lsh_index_version".into(), "0".into());
        let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
        let v0_fields: Vec<Arc<Field>> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| {
                if f.name() == lance_core::ROW_ADDR {
                    Arc::new(Field::new(
                        lance_core::ROW_ID,
                        f.data_type().clone(),
                        f.is_nullable(),
                    ))
                } else {
                    Arc::clone(f)
                }
            })
            .collect();
        let v0_schema = Arc::new(Schema::new(v0_fields));
        let v0_batch = RecordBatch::try_new(v0_schema.clone(), batch.columns().to_vec()).unwrap();
        let mut writer = mh_store
            .new_index_file(SIGNATURES_FILENAME, v0_schema)
            .await
            .unwrap();
        writer.write_record_batch(v0_batch).await.unwrap();
        writer.finish_with_metadata(meta).await.unwrap();

        let err = plugin
            .load_index_with_remapping(
                mh_store,
                &json_mh_details,
                JSON_ROW_ADDR_DOMAIN_VERSION,
                Some(Arc::new(TestJsonBatchRemapper {
                    map: HashMap::new(),
                })),
                &LanceCache::no_cache(),
            )
            .await
            .err()
            .unwrap();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // 4. Direct target-level verification for JSON-wrapped LabelList v2.
        let (ll_store, _ll_dir) = local_json_index_store();
        let ll_trainer = crate::scalar::label_list::LabelListIndexPlugin
            .basic_trainer()
            .unwrap();
        let ll_field = Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        );
        let ll_req = ll_trainer.new_training_request("{}", &ll_field).unwrap();
        let mut lb =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
        lb.values().append_value("red");
        lb.append(true);
        lb.values().append_value("blue");
        lb.append(true);
        let ll_schema = Arc::new(Schema::new(vec![
            Field::new(
                VALUE_COLUMN_NAME,
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
            Field::new(lance_core::ROW_ADDR, DataType::UInt64, false),
        ]));
        let ll_batch = RecordBatch::try_new(
            ll_schema.clone(),
            vec![
                Arc::new(lb.finish()),
                Arc::new(arrow_array::UInt64Array::from(vec![0u64, 1u64])),
            ],
        )
        .unwrap();
        let ll_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            ll_schema,
            futures::stream::iter(vec![Ok(ll_batch)]),
        ));
        let ll_created = ll_trainer
            .train_index(ll_stream, ll_store.as_ref(), ll_req, None, noop_progress())
            .await
            .unwrap();
        let json_ll_details = prost_types::Any::from_msg(&crate::pb::JsonIndexDetails {
            path: "tags".into(),
            target_details: Some(ll_created.index_details),
            target_index_version: Some(ll_created.index_version),
            target_data_type: 0,
        })
        .unwrap();
        let ll_remapper = Arc::new(TestJsonBatchRemapper {
            map: HashMap::from([(1u64, Some((9u64 << 32) | 4))]),
        });
        let loaded_json_ll = plugin
            .load_index_with_remapping(
                ll_store,
                &json_ll_details,
                JSON_ROW_ADDR_DOMAIN_VERSION,
                Some(ll_remapper),
                &LanceCache::with_capacity(16 << 20),
            )
            .await
            .unwrap();
        let ll_query = JsonQuery::new(
            Arc::new(crate::scalar::LabelListQuery::HasAnyLabel(vec![
                ScalarValue::Utf8(Some("blue".into())),
            ])),
            "tags".into(),
        );
        assert_eq!(
            loaded_json_ll
                .search(&ll_query, &NoOpMetricsCollector)
                .await
                .unwrap(),
            SearchResult::exact(RowAddrTreeMap::from_iter([(9u64 << 32) | 4]))
        );
    }

    #[tokio::test]
    async fn test_infer_json_type_reactive_spill_under_small_memory_pool_and_cancel() {
        use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};
        use futures::stream;

        // Exact Astra r2 P1 #3 counterexample: 4 MiB null-only prefix under a
        // 1 MiB FairSpillPool (well below the 8 MiB default memory_limit cap).
        let big_pad = "x".repeat(4096);
        let null_doc = format!(r#"{{"other":"{big_pad}"}}"#);
        let typed_doc = format!(r#"{{"other":"{big_pad}","target":42}}"#);

        let mut null_batches = Vec::new();
        for batch_idx in 0..16u64 {
            let docs = vec![null_doc.as_str(); 64];
            let addrs: Vec<u64> = (0..64).map(|i| batch_idx * 64 + i).collect();
            null_batches.push(json_update_batch(&docs, addrs));
        }
        let typed_batch = json_update_batch(&[typed_doc.as_str()], vec![1024]);
        let tail_batch = json_update_batch(&[r#"{"target":99}"#], vec![1025]);
        let schema = typed_batch.schema();

        let make_stream = || {
            let mut all = null_batches.clone();
            all.push(typed_batch.clone());
            all.push(tail_batch.clone());
            let raw: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                stream::iter(all.into_iter().map(Ok)),
            ));
            JsonIndexPlugin::extract_json(raw, "target".to_string()).unwrap()
        };

        // Extracted null-only prefix is ~44 KiB across 16 batches, which is far
        // below `JSON_TYPE_INFERENCE_MEMORY_LIMIT` (8 MiB) yet exceeds a 16 KiB
        // `FairSpillPool`, forcing reactive spill via `MemoryPool::try_grow`.
        let pool_limit = 16 * 1024;
        let peak_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            pool_limit,
        ))));
        let dyn_pool: Arc<dyn MemoryPool> = Arc::clone(&peak_pool) as Arc<dyn MemoryPool>;
        let runtime = runtime_env_with_memory_pool(dyn_pool, None).unwrap();

        let (mut replayed, inferred) = JsonIndexPlugin::infer_json_type(
            make_stream(),
            "target",
            JSON_TYPE_INFERENCE_MEMORY_LIMIT,
            runtime,
        )
        .await
        .unwrap();
        assert_eq!(inferred, DataType::Int64);
        assert!(
            peak_pool.peak_reserved() > 0 && peak_pool.peak_reserved() <= pool_limit,
            "expected reactive spill peak in (0, {pool_limit}], got {}",
            peak_pool.peak_reserved()
        );
        // Because the prefix spilled and `typed_batch` was appended to the spill
        // file, live reservation is 0 before replay even starts.
        assert_eq!(peak_pool.reserved(), 0);

        let mut total_rows = 0usize;
        while let Some(batch) = replayed.try_next().await.unwrap() {
            total_rows += batch.num_rows();
        }
        assert_eq!(total_rows, 16 * 64 + 2);
        assert_eq!(peak_pool.reserved(), 0);

        // In-memory prefix + early drop/cancellation must free 100% of reserved bytes.
        let small_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            32 * 1024 * 1024,
        ))));
        let small_runtime =
            runtime_env_with_memory_pool(Arc::clone(&small_pool) as Arc<dyn MemoryPool>, None)
                .unwrap();
        let (replayed_in_mem, inferred2) = JsonIndexPlugin::infer_json_type(
            make_stream(),
            "target",
            JSON_TYPE_INFERENCE_MEMORY_LIMIT,
            small_runtime,
        )
        .await
        .unwrap();
        assert_eq!(inferred2, DataType::Int64);
        assert!(small_pool.peak_reserved() > 0);
        // Drop before draining to verify RAII release on early cancellation.
        drop(replayed_in_mem);
        assert_eq!(small_pool.reserved(), 0);

        // Empty null prefix + wide first typed batch exceeding a tight pool MUST
        // spill and drop immediately rather than retaining an unaccounted batch.
        let wide_val = "w".repeat(8 * 1024);
        let wide_doc = format!(r#"{{"target":"{wide_val}"}}"#);
        let wide_docs = vec![wide_doc.as_str(); 8];
        let wide_batch = json_update_batch(&wide_docs, (0..8u64).collect());
        let wide_raw: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            wide_batch.schema(),
            stream::iter(vec![
                Ok(wide_batch),
                Ok(json_update_batch(&[r#"{"target":"tail"}"#], vec![8])),
            ]),
        ));
        let wide_extracted = JsonIndexPlugin::extract_json(wide_raw, "target".to_string()).unwrap();
        let tiny_pool_limit = 16 * 1024;
        let tiny_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            tiny_pool_limit,
        ))));
        let tiny_runtime =
            runtime_env_with_memory_pool(Arc::clone(&tiny_pool) as Arc<dyn MemoryPool>, None)
                .unwrap();
        let (mut wide_replayed, wide_inferred) = JsonIndexPlugin::infer_json_type(
            wide_extracted,
            "target",
            JSON_TYPE_INFERENCE_MEMORY_LIMIT,
            tiny_runtime.clone(),
        )
        .await
        .unwrap();
        assert_eq!(wide_inferred, DataType::Utf8);
        assert!(tiny_pool.peak_reserved() <= tiny_pool_limit);
        assert_eq!(
            tiny_pool.reserved(),
            0,
            "wide first typed batch must be spilled, not held unreserved in memory"
        );
        assert_eq!(
            tiny_runtime
                .disk_manager
                .spilling_progress()
                .active_files_count,
            1,
            "wide first typed batch exceeding tiny pool must create a real spill file"
        );
        assert!(
            tiny_runtime.disk_manager.used_disk_space() > 0,
            "wide first typed batch spill must write non-zero bytes to disk"
        );
        let mut wide_rows = 0usize;
        while let Some(b) = wide_replayed.try_next().await.unwrap() {
            wide_rows += b.num_rows();
        }
        assert_eq!(wide_rows, 9);
        assert_eq!(tiny_pool.reserved(), 0);
        assert_inference_spill_released(&tiny_runtime);
    }

    #[tokio::test]
    async fn test_json_index_threads_shared_memory_pool_through_train_and_merge() {
        use crate::metrics::NoOpMetricsCollector;
        use crate::progress::noop_progress;
        use crate::scalar::BuiltinIndexType;
        use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};
        use lance_select::RowAddrTreeMap;

        let registry = Arc::new(IndexPluginRegistry::with_default_plugins());
        let plugin = JsonIndexPlugin::default();
        plugin.attach_registry(Arc::clone(&registry));

        for target_type in [BuiltinIndexType::BTree, BuiltinIndexType::Bitmap] {
            let (store, _dir) = local_json_index_store();
            let params: ScalarIndexParams = JsonIndexParameters::new(
                "val",
                ScalarIndexParams::for_builtin(target_type.clone()),
            )
            .into();
            let field = Field::new("doc", DataType::LargeBinary, true);
            let mut req = plugin
                .new_training_request(params.params.as_deref().unwrap(), &field)
                .unwrap();

            let peak_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
                16 * 1024 * 1024,
            ))));
            req.set_memory_pool(Arc::clone(&peak_pool) as Arc<dyn MemoryPool>);

            let docs: Vec<String> = (0..256).map(|i| format!(r#"{{"val":{i}}}"#)).collect();
            let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
            let addrs: Vec<u64> = (0..256).collect();
            let created = plugin
                .train_index(
                    json_update_stream(&doc_refs, addrs),
                    store.as_ref(),
                    req,
                    None,
                    noop_progress(),
                )
                .await
                .unwrap();
            assert!(
                peak_pool.peak_reserved() > 0,
                "JSON target {target_type:?} must record reservations on caller pool"
            );
            assert_eq!(peak_pool.reserved(), 0);

            let loaded = plugin
                .load_index(
                    store,
                    &created.index_details,
                    created.index_version,
                    None,
                    &LanceCache::no_cache(),
                )
                .await
                .unwrap();
            let json = loaded.as_any().downcast_ref::<JsonIndex>().unwrap();

            let merge_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
                16 * 1024 * 1024,
            ))));
            let dyn_merge_pool: Arc<dyn MemoryPool> =
                Arc::clone(&merge_pool) as Arc<dyn MemoryPool>;
            let new_docs: Vec<String> = (256..384).map(|i| format!(r#"{{"val":{i}}}"#)).collect();
            let new_refs: Vec<&str> = new_docs.iter().map(String::as_str).collect();
            let new_addrs: Vec<u64> = (256..384).collect();
            let prepared = json
                .prepare_update_data_with_memory_pool(
                    json_update_stream(&new_refs, new_addrs),
                    Some(Arc::clone(&dyn_merge_pool)),
                )
                .await
                .unwrap();
            let (dest_store, _dest_dir) = local_json_index_store();
            let merged_target = match target_type {
                BuiltinIndexType::BTree => {
                    let btree = json
                        .target_index()
                        .as_any()
                        .downcast_ref::<BTreeIndex>()
                        .unwrap();
                    BTreeIndex::merge_segments_with_memory_pool(
                        &[Arc::new(btree.clone())],
                        prepared,
                        dest_store.as_ref(),
                        &[None],
                        Arc::clone(&dyn_merge_pool),
                    )
                    .await
                    .unwrap()
                }
                BuiltinIndexType::Bitmap => {
                    let bitmap = json
                        .target_index()
                        .as_any()
                        .downcast_ref::<BitmapIndex>()
                        .unwrap();
                    BitmapIndex::merge_segments_with_memory_pool(
                        &[Arc::new(bitmap.clone())],
                        prepared,
                        dest_store.as_ref(),
                        &[None],
                        Arc::clone(&dyn_merge_pool),
                    )
                    .await
                    .unwrap()
                }
                _ => unreachable!(),
            };
            assert!(merge_pool.peak_reserved() > 0);
            assert_eq!(merge_pool.reserved(), 0);
            let wrapped = json.wrap_target(merged_target).unwrap();
            let reloaded = plugin
                .load_index(
                    dest_store,
                    &wrapped.index_details,
                    wrapped.index_version,
                    None,
                    &LanceCache::no_cache(),
                )
                .await
                .unwrap();
            let query = JsonQuery::new(
                Arc::new(SargableQuery::Equals(ScalarValue::Int64(Some(300)))),
                "val".into(),
            );
            assert_eq!(
                reloaded
                    .search(&query, &NoOpMetricsCollector)
                    .await
                    .unwrap(),
                SearchResult::exact(RowAddrTreeMap::from_iter([300u64]))
            );
        }
    }
}
