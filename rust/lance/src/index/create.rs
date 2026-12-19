// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::segment::{written_minor_version, written_minor_version_for_segment};
use crate::{
    Error, Result,
    dataset::{
        Dataset,
        transaction::{Operation, TransactionBuilder},
        write::{CommitArtifacts, CommitBuilder},
    },
    index::{
        DatasetIndexExt, IndexSegment, IntoIndexSegment,
        field_dependencies::{fields_with_dependencies, input_field_ids},
        frag_reuse::OpenPurpose,
        frag_reuse_with_stable_row_ids::{
            ensure_index_allowed_with_frag_reuse, ensure_vector_build_allowed_with_frag_reuse,
        },
        lifecycle::build_index_metadata_from_segments,
        loading::{DatasetIndexInternalExt, load_all_indices, load_all_indices_by_name},
        memory_progress::{ObservedBuild, index_type_label},
        scalar::build_scalar_index,
        vector::details::{vector_index_details, vector_index_details_default},
        vector::{
            LANCE_VECTOR_INDEX, StageParams, VectorIndexParams, build_distributed_vector_index,
            build_empty_vector_index, build_filtered_vector_index, build_vector_index,
            vector_index_version_for,
        },
    },
};
use futures::{FutureExt, future::BoxFuture};
use lance_core::datatypes::format_field_path;
use lance_core::memory::ObservedOperation;
use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use lance_index::{IndexParams, IndexType, registry::plugin_name_from_details_url};
use lance_index::{
    metrics::NoOpMetricsCollector,
    scalar::{
        BuiltinIndexType, LANCE_SCALAR_INDEX, ScalarIndexParams,
        inverted::tokenizer::InvertedIndexParams,
    },
};
use lance_table::format::{IndexMetadata, list_index_files_with_sizes};
use std::{collections::HashMap, future::IntoFuture, sync::Arc};
use tracing::{Instrument, instrument, warn};
use uuid::Uuid;

use arrow_array::RecordBatchReader;
use datafusion::physical_plan::SendableRecordBatchStream;
use lance_datafusion::utils::reader_to_stream;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
/// Generate default index name from field path.
///
/// Joins field names with `.` to create the base index name.
/// For example: `["meta-data", "user-id"]` -> `"meta-data.user-id"`
pub(super) fn default_index_name(fields: &[&str]) -> String {
    if fields.iter().any(|f| f.contains('.')) {
        format_field_path(fields)
    } else {
        fields.join(".")
    }
}

pub(super) fn resolved_inverted_params(params: &ScalarIndexParams) -> Result<InvertedIndexParams> {
    let provided = params
        .params
        .as_deref()
        .map(serde_json::from_str::<serde_json::Value>)
        .transpose()?
        .unwrap_or_else(|| serde_json::json!({}));
    provided.as_object().ok_or_else(|| {
        Error::invalid_input("inverted index parameters must be a JSON object".to_string())
    })?;
    Ok(serde_json::from_value(provided)?)
}

fn scalar_params_from_inverted(params: &InvertedIndexParams) -> Result<ScalarIndexParams> {
    Ok(ScalarIndexParams::new("inverted".to_string()).with_params(&params.to_training_json()?))
}

struct ResolvedSegmentTarget {
    column: String,
    field_id: i32,
    default_name_prefix: String,
    inverted_params: Option<InvertedIndexParams>,
}

/// Shared build configuration for [`CreateIndexBuilder`] and [`IndexSegmentBuilder`].
struct IndexBuildOptions<'a> {
    columns: Vec<String>,
    index_type: IndexType,
    params: &'a dyn IndexParams,
    train: bool,
    fragments: Option<Vec<u32>>,
    index_uuid: Option<Uuid>,
    preprocessed_data: Option<(SendableRecordBatchStream, TrainingCriteria)>,
    progress: Arc<dyn IndexBuildProgress>,
    /// `None` when the build is part of an operation it would misreport.
    memory_operation: Option<ObservedOperation>,
    /// Skips checks that only new indexes must pass (see [`InvertedIndexParams::validate_for_creation`]).
    is_copy_of_existing: bool,
}

impl<'a> IndexBuildOptions<'a> {
    fn new(columns: &[&str], index_type: IndexType, params: &'a dyn IndexParams) -> Self {
        lance_index::registry::ensure_table_details_capabilities_registered();
        Self {
            columns: columns.iter().map(|s| s.to_string()).collect(),
            index_type,
            params,
            train: true,
            fragments: None,
            index_uuid: None,
            preprocessed_data: None,
            progress: Arc::new(NoopIndexBuildProgress),
            memory_operation: Some(ObservedOperation::CreateIndex),
            is_copy_of_existing: false,
        }
    }

    fn with_preprocessed_data(self, reader: Box<dyn RecordBatchReader + Send + 'static>) -> Self {
        self.with_preprocessed_stream(
            reader_to_stream(reader),
            TrainingCriteria::new(TrainingOrdering::Values).with_row_addr(),
        )
    }

    fn with_preprocessed_stream(
        mut self,
        stream: SendableRecordBatchStream,
        criteria: TrainingCriteria,
    ) -> Self {
        self.preprocessed_data = Some((stream, criteria));
        self
    }

    fn can_record_build(&self) -> bool {
        self.index_uuid.is_none() && self.preprocessed_data.is_none()
    }

    fn resolve_target(
        &self,
        schema: &lance_core::datatypes::Schema,
    ) -> Result<ResolvedSegmentTarget> {
        resolve_segment_target(
            schema,
            &self.columns,
            self.index_type,
            self.params,
            self.is_copy_of_existing,
        )
    }

    fn observe_build(&self, train: bool) -> Result<ObservedBuild> {
        match self.memory_operation {
            Some(operation) if train => {
                ObservedBuild::start(self.progress.clone(), operation, || {
                    index_type_label(self.index_type, self.params)
                })
            }
            _ => Ok(ObservedBuild::unobserved(self.progress.clone())),
        }
    }
}

fn resolve_segment_target(
    schema: &lance_core::datatypes::Schema,
    columns: &[String],
    index_type: IndexType,
    params: &dyn IndexParams,
    is_copy_of_existing: bool,
) -> Result<ResolvedSegmentTarget> {
    if columns.len() != 1 {
        return Err(Error::index(
            "Only support building index on 1 column at the moment".to_string(),
        ));
    }
    let column_input = &columns[0];
    let scalar_fts_request = index_type == IndexType::Scalar
        && params
            .as_any()
            .downcast_ref::<ScalarIndexParams>()
            .is_some_and(|params| {
                scalar_plugin_name(&params.index_type).eq_ignore_ascii_case("inverted")
            });
    let inverted_params = if index_type == IndexType::Inverted {
        if let Some(params) = params.as_any().downcast_ref::<InvertedIndexParams>() {
            Some(params.clone())
        } else if let Some(params) = params.as_any().downcast_ref::<ScalarIndexParams>() {
            Some(resolved_inverted_params(params)?)
        } else {
            return Err(Error::index(
                "Inverted index type must take InvertedIndexParams or ScalarIndexParams"
                    .to_string(),
            ));
        }
    } else if scalar_fts_request {
        Some(resolved_inverted_params(
            params
                .as_any()
                .downcast_ref::<ScalarIndexParams>()
                .expect("scalar_fts_request verified scalar params"),
        )?)
    } else {
        None
    };
    if let Some(params) = &inverted_params
        && !is_copy_of_existing
    {
        params.validate_for_creation()?;
    }
    let resolved_fts_field = if let Some(params) = &inverted_params {
        Some(crate::index::scalar::inverted::resolve_fts_field(
            schema,
            column_input,
            params.get_document_granularity(),
        )?)
    } else {
        None
    };
    let lookup_column = resolved_fts_field
        .as_ref()
        .map(|resolved| resolved.root_column.as_str())
        .unwrap_or(column_input);
    // Use case-insensitive lookup for both simple and nested paths.
    // resolve_case_insensitive tries exact match first, then falls back to case-insensitive.
    let Some(field_path) = schema.resolve_case_insensitive(lookup_column) else {
        return Err(Error::index(format!(
            "CreateIndex: column '{column_input}' does not exist"
        )));
    };
    let field = if let Some(resolved) = &resolved_fts_field {
        schema.field_by_id(resolved.final_field_id).ok_or_else(|| {
            Error::index(format!(
                "CreateIndex: FTS field path '{column_input}' resolved to missing field id {}",
                resolved.final_field_id
            ))
        })?
    } else {
        *field_path.last().ok_or_else(|| {
            Error::index(format!(
                "CreateIndex: column '{column_input}' resolved to an empty field path"
            ))
        })?
    };
    // Reconstruct the column path with correct case from schema
    // Use quoted format for SQL parsing (special chars are quoted)
    let names: Vec<&str> = field_path.iter().map(|f| f.name.as_str()).collect();
    let quoted_column: String = format_field_path(&names);
    let column = resolved_fts_field
        .as_ref()
        .map(|resolved| resolved.canonical_path.clone())
        .unwrap_or(quoted_column);
    let default_name_prefix = resolved_fts_field
        .as_ref()
        .map(|resolved| {
            if resolved.document_granularity.is_list_element() {
                format!("{}_list_element", resolved.canonical_path)
            } else {
                resolved.canonical_path.clone()
            }
        })
        .unwrap_or_else(|| default_index_name(&names));
    Ok(ResolvedSegmentTarget {
        column,
        field_id: field.id,
        default_name_prefix,
        inverted_params,
    })
}

/// Read-only builder for constructing a single uncommitted [`IndexSegment`] from
/// an immutable [`Dataset`].
///
/// Unlike [`CreateIndexBuilder`], this does not require `&mut Dataset`, does not
/// load manifest index metadata or check logical index name collisions, and does
/// not open the fragment reuse index for scalar builds.
pub struct IndexSegmentBuilder<'a> {
    dataset: &'a Dataset,
    options: IndexBuildOptions<'a>,
    name_hint: Option<String>,
}

impl<'a> IndexSegmentBuilder<'a> {
    pub fn new(
        dataset: &'a Dataset,
        columns: &[&str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> Self {
        Self {
            dataset,
            options: IndexBuildOptions::new(columns, index_type, params),
            name_hint: None,
        }
    }

    pub(crate) fn name_hint(mut self, name: String) -> Self {
        self.name_hint = Some(name);
        self
    }

    pub fn train(mut self, train: bool) -> Self {
        self.options.train = train;
        self
    }

    pub fn fragments(mut self, fragment_ids: Vec<u32>) -> Self {
        self.options.fragments = Some(fragment_ids);
        self
    }

    pub fn index_uuid(mut self, uuid: Uuid) -> Self {
        self.options.index_uuid = Some(uuid);
        self
    }

    /// Train from rows already in the B-tree's shape: sorted by value, each
    /// with its row address. An index that needs another order or other id
    /// columns is refused; one that accepts any order takes these rows as is.
    pub fn preprocessed_data(
        mut self,
        reader: Box<dyn RecordBatchReader + Send + 'static>,
    ) -> Self {
        self.options = self.options.with_preprocessed_data(reader);
        self
    }

    pub fn progress(mut self, p: Arc<dyn IndexBuildProgress>) -> Self {
        self.options.progress = p;
        self
    }

    /// Observes no build of its own, for a build that is only one step of
    /// another operation.
    pub(crate) fn without_memory_observation(mut self) -> Self {
        self.options.memory_operation = None;
        self
    }

    /// Build the uncommitted physical [`IndexSegment`] without mutating or
    /// committing to the dataset.
    #[instrument(skip_all)]
    pub async fn execute(mut self) -> Result<IndexSegment> {
        let mut artifacts = CommitArtifacts::new();
        let can_record_build = self.options.can_record_build();
        let result = async {
            let (segment, observed) = execute_segment(
                &mut self.options,
                self.dataset,
                self.name_hint.as_deref(),
                &mut artifacts,
                None,
            )
            .await?;
            if can_record_build {
                super::provenance::record_built_segment_coverage(self.dataset, &segment).await?;
            }
            Ok::<_, Error>((segment, observed))
        }
        .await;
        if result.is_err() {
            artifacts
                .reclaim(
                    &self.dataset.table_state.object_store,
                    &self.dataset.table_state.base,
                )
                .await;
        }
        let (segment, observed) = result?;
        observed.finish();
        Ok(segment)
    }
}

fn execute_segment<'a>(
    options: &'a mut IndexBuildOptions<'_>,
    dataset: &'a Dataset,
    name_hint: Option<&'a str>,
    artifacts: &'a mut CommitArtifacts,
    pre_resolved: Option<ResolvedSegmentTarget>,
) -> BoxFuture<'a, Result<(IndexSegment, ObservedBuild)>> {
    async move {
        let target = match pre_resolved {
            Some(target) => target,
            None => options.resolve_target(dataset.schema())?,
        };
        let column = target.column.as_str();

        // A fragment list naming the whole table is a whole-table build, not a
        // subset: `effective_vector_fragments` normalizes it to `None` so a
        // retrain gets the same row floor as a create.
        let vector_fragments_for_validation =
            is_builtin_vector_index(options.index_type, options.params)
                .then(|| effective_vector_fragments(dataset, options.fragments.as_deref()))
                .flatten();
        let vector_minimum_rows = match options.params.as_any().downcast_ref::<VectorIndexParams>()
        {
            Some(params) => {
                params.validate_quantizer_params()?;
                Some(super::vector::vector_training_minimum_rows(&params.stages))
            }
            None => None,
        };
        let train = should_train_index(
            dataset,
            options.train,
            vector_fragments_for_validation.as_deref(),
            vector_minimum_rows,
            column,
        )
        .await?;

        // A definition does not record supplied centroids, so deferring would
        // silently train a different model later.
        if !train
            && options.train
            && !dataset.table_state.fragment_bitmap.is_empty()
            && let Some(params) = options.params.as_any().downcast_ref::<VectorIndexParams>()
            && vector_params_have_precomputed_ivf(params)
        {
            return Err(Error::invalid_input(format!(
                "column '{column}' holds too few vectors to train this index, and an \
                 untrained index cannot keep the supplied IVF centroids; build it once \
                 the column holds at least {} vectors",
                super::vector::vector_training_minimum_rows(&params.stages)
            )));
        }

        if !train
            && let Some(requested) = options
                .params
                .as_any()
                .downcast_ref::<VectorIndexParams>()
                .and_then(|params| {
                    params.stages.iter().find_map(|stage| match stage {
                        StageParams::Ivf(ivf) => ivf.num_partitions,
                        _ => None,
                    })
                })
        {
            warn!(
                column,
                requested_num_partitions = requested,
                "Not enough rows to train even one partition, so the index is \
                 recorded empty and will be trained once more data arrives. Its \
                 partition count will come from target_partition_size then, not \
                 from the num_partitions requested here."
            );
        }

        ensure_index_uuid_allowed(
            options.index_type,
            options.params,
            options.fragments.as_deref(),
            options.index_uuid.as_ref(),
        )?;

        let index_id = options.index_uuid.unwrap_or_else(Uuid::new_v4);
        let index_dir = dataset.indices_dir().join(index_id.to_string());
        if options.index_uuid.is_none() {
            artifacts.push_minted_index_dir(index_dir);
        } else if dataset
            .table_state
            .object_store
            .exists(&index_dir.join(super::provenance::STAGED_COVERAGE_FILE))
            .await?
        {
            return Err(Error::invalid_input(format!(
                "Index UUID {index_id} already belongs to a staged build"
            )));
        }
        let mut output_index_uuid = index_id;
        let observed = options.observe_build(train)?;
        let progress = observed.progress();
        let covering_fields = match &target.inverted_params {
            Some(params) => crate::index::fts_covering::resolve(dataset, &params.covering_columns)?,
            None => vec![],
        };
        let created_index = match (options.index_type, options.params.index_name()) {
            (
                IndexType::Bitmap
                | IndexType::BTree
                | IndexType::Inverted
                | IndexType::NGram
                | IndexType::Fm
                | IndexType::ZoneMap
                | IndexType::BloomFilter
                | IndexType::LabelList
                | IndexType::RTree
                | IndexType::MinHashLsh,
                LANCE_SCALAR_INDEX,
            ) => {
                let base_params = ScalarIndexParams::for_builtin(options.index_type.try_into()?);

                // If custom params were provided, extract the params JSON and apply it
                let mut params = if let Some(params_json) = options
                    .params
                    .as_any()
                    .downcast_ref::<ScalarIndexParams>()
                    .and_then(|provided_params| provided_params.params.as_deref())
                {
                    let json_value = serde_json::from_str::<serde_json::Value>(params_json)
                        .map_err(|e| {
                            Error::invalid_input(format!(
                                "Invalid JSON params for {} index: {e}",
                                options.index_type
                            ))
                        })?;
                    base_params.with_params(&json_value)
                } else {
                    base_params
                };
                if let Some(inverted_params) = &target.inverted_params {
                    params = scalar_params_from_inverted(inverted_params)?;
                }

                let preprocessed_data = options.preprocessed_data.take();
                build_scalar_index(
                    dataset,
                    column,
                    index_id,
                    &params,
                    train,
                    options.fragments.clone(),
                    preprocessed_data,
                    progress.clone(),
                )
                .await
                .map(|created| (created.index_details, created.index_version, created.files))?
            }
            (IndexType::Scalar, LANCE_SCALAR_INDEX) => {
                let params = options
                    .params
                    .as_any()
                    .downcast_ref::<ScalarIndexParams>()
                    .ok_or_else(|| {
                        Error::index("Scalar index type must take a ScalarIndexParams".to_string())
                    })?
                    .clone();
                let params = if let Some(inverted_params) = &target.inverted_params {
                    scalar_params_from_inverted(inverted_params)?
                } else {
                    params
                };
                build_scalar_index(
                    dataset,
                    column,
                    index_id,
                    &params,
                    train,
                    options.fragments.clone(),
                    None,
                    progress.clone(),
                )
                .await
                .map(|created| (created.index_details, created.index_version, created.files))?
            }
            (IndexType::Inverted, _) => {
                let inverted_params = target
                    .inverted_params
                    .as_ref()
                    .expect("IndexType::Inverted parameters were resolved above");

                let params = scalar_params_from_inverted(inverted_params)?;
                build_scalar_index(
                    dataset,
                    column,
                    index_id,
                    &params,
                    train,
                    options.fragments.clone(),
                    None,
                    progress.clone(),
                )
                .await
                .map(|created| (created.index_details, created.index_version, created.files))?
            }
            (
                IndexType::Vector
                | IndexType::IvfPq
                | IndexType::IvfSq
                | IndexType::IvfFlat
                | IndexType::IvfRq
                | IndexType::IvfHnswFlat
                | IndexType::IvfHnswPq
                | IndexType::IvfHnswSq
                | IndexType::IvfHnswRq,
                LANCE_VECTOR_INDEX,
            ) => {
                let vec_params = options
                    .params
                    .as_any()
                    .downcast_ref::<VectorIndexParams>()
                    .ok_or_else(|| {
                        Error::index("Vector index type must take a VectorIndexParams".to_string())
                    })?;
                let index_version =
                    vector_index_version_for(dataset, vec_params.index_type(), vec_params);
                let vector_label = name_hint.unwrap_or(column);

                let effective_fragments =
                    effective_vector_fragments(dataset, options.fragments.as_deref());
                let (files, built_target) = if train {
                    // Only vector index builds consume the fragment reuse index during build.
                    let fri = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
                    if let Some(fragments) = effective_fragments.as_deref() {
                        if vector_params_have_precomputed_ivf(vec_params) {
                            let (segment_uuid, files) = Box::pin(build_distributed_vector_index(
                                dataset,
                                column,
                                vector_label,
                                index_id,
                                vec_params,
                                fri,
                                fragments,
                                progress.clone(),
                            ))
                            .await?;
                            output_index_uuid = segment_uuid;
                            (files, None)
                        } else {
                            let built = Box::pin(build_filtered_vector_index(
                                dataset,
                                column,
                                vector_label,
                                index_id,
                                vec_params,
                                fri,
                                fragments,
                                progress.clone(),
                            ))
                            .await?;
                            (built.files, built.target_partition_size)
                        }
                    } else {
                        let built = Box::pin(build_vector_index(
                            dataset,
                            column,
                            vector_label,
                            index_id,
                            vec_params,
                            fri,
                            progress.clone(),
                        ))
                        .await?;
                        (built.files, built.target_partition_size)
                    }
                } else {
                    let files = build_empty_vector_index(
                        dataset,
                        column,
                        vector_label,
                        index_id,
                        vec_params,
                    )
                    .await?;
                    (files, None)
                };
                (
                    vector_index_details(vec_params, built_target),
                    index_version,
                    files,
                )
            }
            (IndexType::Vector, name)
                if dataset
                    .session
                    .index_extensions
                    .contains_key(&(IndexType::Vector, name.to_string())) =>
            {
                let ext = dataset
                    .session
                    .index_extensions
                    .get(&(IndexType::Vector, name.to_string()))
                    .expect("already checked")
                    .clone()
                    .to_vector()
                    .ok_or(Error::internal(
                        "unable to cast index extension to vector".to_string(),
                    ))?;

                if train {
                    ext.create_index(dataset, column, &index_id, options.params)
                        .await?;
                }
                let index_dir = dataset.indices_dir().join(index_id.to_string());
                let files =
                    list_index_files_with_sizes(&dataset.table_state.object_store, &index_dir)
                        .await?;
                (
                    vector_index_details_default(),
                    // An extension writes its own files and this build cannot
                    // tell which domain they are keyed in, so it keeps the
                    // version vector indices carried before the row-address
                    // migration rather than claiming addresses for it.
                    options.index_type.row_id_domain_version() as u32,
                    files,
                )
            }
            (IndexType::FragmentReuse, _) => {
                return Err(Error::index(
                    "Fragment reuse index can only be created through compaction".to_string(),
                ));
            }
            (index_type, index_name) => {
                return Err(Error::index(format!(
                    "Index type {index_type} with name {index_name} is not supported"
                )));
            }
        };

        let (created_index_details, created_index_version, created_index_files) = created_index;
        let fields =
            fields_with_dependencies(dataset.schema(), &[target.field_id], &created_index_details)?;
        let fragment_bitmap: Vec<u32> = if train {
            match &options.fragments {
                Some(fragment_ids) => fragment_ids.clone(),
                None => dataset
                    .table_state
                    .fragment_bitmap
                    .as_ref()
                    .iter()
                    .collect(),
            }
        } else {
            Vec::new()
        };
        let details = Arc::new(created_index_details);
        let index_version = created_index_version as i32;
        let minor_version = written_minor_version_for_segment(index_version, &details);
        let mut segment = IndexSegment::new(
            output_index_uuid,
            fragment_bitmap,
            fields,
            details,
            index_version,
            dataset.manifest.version,
            covering_fields,
        )
        .with_files(created_index_files)
        .with_created_at(Some(chrono::Utc::now()))
        .with_minor_version(minor_version);
        crate::index::fts_covering::record_build_segment(&mut segment, dataset).await?;
        Ok((segment, observed))
    }
    .boxed()
}

impl<'a> IntoFuture for IndexSegmentBuilder<'a> {
    type Output = Result<IndexSegment>;
    type IntoFuture = BoxFuture<'a, Result<IndexSegment>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.execute())
    }
}

pub struct CreateIndexBuilder<'a> {
    dataset: &'a mut Dataset,
    options: IndexBuildOptions<'a>,
    name: Option<String>,
    replace: bool,
    /// Transaction properties to store with this commit.
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

impl<'a> CreateIndexBuilder<'a> {
    pub fn new(
        dataset: &'a mut Dataset,
        columns: &[&str],
        index_type: IndexType,
        params: &'a dyn IndexParams,
    ) -> Self {
        Self {
            dataset,
            options: IndexBuildOptions::new(columns, index_type, params),
            name: None,
            replace: false,
            transaction_properties: None,
        }
    }

    /// Mark the parameters as copied from an existing index, skipping the checks
    /// only new indexes must pass.
    pub(crate) fn copy_of_existing(mut self) -> Self {
        self.options.is_copy_of_existing = true;
        self
    }

    pub fn name(mut self, name: String) -> Self {
        self.name = Some(name);
        self
    }

    pub fn replace(mut self, replace: bool) -> Self {
        self.replace = replace;
        self
    }

    pub fn train(mut self, train: bool) -> Self {
        self.options.train = train;
        self
    }

    pub fn fragments(mut self, fragment_ids: Vec<u32>) -> Self {
        self.options.fragments = Some(fragment_ids);
        self
    }

    pub fn index_uuid(mut self, uuid: Uuid) -> Self {
        self.options.index_uuid = Some(uuid);
        self
    }

    /// Train from rows already in the B-tree's shape: sorted by value, each
    /// with its row address. An index that needs another order or other id
    /// columns is refused; one that accepts any order takes these rows as is.
    pub fn preprocessed_data(
        mut self,
        reader: Box<dyn RecordBatchReader + Send + 'static>,
    ) -> Self {
        self.options = self.options.with_preprocessed_data(reader);
        self
    }

    /// Train a scalar index from rows already prepared in the shape `criteria`
    /// describes. An index that trains from another shape is refused.
    pub(crate) fn preprocessed_stream(
        mut self,
        stream: SendableRecordBatchStream,
        criteria: TrainingCriteria,
    ) -> Self {
        self.options = self.options.with_preprocessed_stream(stream, criteria);
        self
    }

    pub fn progress(mut self, p: Arc<dyn IndexBuildProgress>) -> Self {
        self.options.progress = p;
        self
    }

    /// Observes no build of its own, for a build that is only one step of
    /// another operation: that operation reports the build's stages through the
    /// progress it hands in (see `memory_progress::observing_progress`).
    pub(crate) fn without_memory_observation(mut self) -> Self {
        self.options.memory_operation = None;
        self
    }

    /// Set transaction properties to store with this commit.
    ///
    /// These key-value pairs are stored in the transaction file
    /// and can be read later to identify the source of the commit
    /// (e.g., job_id for tracking completed index jobs).
    pub fn transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    /// Build an index without committing it. A successful result transfers its
    /// files to the caller. On a returned build error, Lance makes a best-effort
    /// attempt to remove directories whose UUIDs it generated for this call.
    /// Caller-supplied UUIDs and cancelled builds remain for dataset cleanup.
    #[instrument(skip_all)]
    pub async fn execute_uncommitted(&mut self) -> Result<IndexMetadata> {
        let mut artifacts = CommitArtifacts::new();
        let can_record_build = self.options.can_record_build();
        let result = async {
            let (index, observed) = self.execute_uncommitted_impl(&mut artifacts).await?;
            if can_record_build {
                super::provenance::record_built_coverage(self.dataset, &index).await?;
            }
            Ok::<_, Error>((index, observed))
        }
        .await;
        if result.is_err() {
            artifacts
                .reclaim(
                    &self.dataset.table_state.object_store,
                    &self.dataset.table_state.base,
                )
                .await;
        }
        let (index_metadata, observed) = result?;
        observed.finish();
        Ok(index_metadata)
    }

    /// Builds the index and returns it with the memory observation of the
    /// build still open, so that a caller that commits the index can finish
    /// the observation once the commit has succeeded.
    fn execute_uncommitted_impl<'b>(
        &'b mut self,
        artifacts: &'b mut CommitArtifacts,
    ) -> BoxFuture<'b, Result<(IndexMetadata, ObservedBuild)>> {
        async move {
            let target = self.options.resolve_target(self.dataset.schema())?;

            // Load indices from the disk. Names are reserved against every index the
            // manifest carries: one this build cannot read still owns its name, and
            // handing that name out again commits two indices under it.
            let indices = load_all_indices(self.dataset).await?;
            if let Some(params) = self
                .options
                .params
                .as_any()
                .downcast_ref::<VectorIndexParams>()
            {
                ensure_vector_build_allowed_with_frag_reuse(
                    self.dataset,
                    &indices,
                    params,
                    &self.options.columns[0],
                )?;
            }

            // Read without consuming: a failed build must leave the requested name in
            // place so a retry commits under it instead of an auto-generated one.
            let index_name = if let Some(name) = self.name.as_deref() {
                name.to_string()
            } else {
                // Generate default name with collision handling.
                // A name is available when there is no existing index with:
                //   - the same name AND different fields, OR
                //   - the same name AND same field BUT a different index kind
                let base_name = format!("{}_idx", target.default_name_prefix);
                let mut candidate = base_name.clone();
                let mut counter = 2; // Start with no suffix, then use _2, _3, ...
                while indices.iter().any(|idx| {
                    // Only the query inputs decide whether this is "the same
                    // field", not the full `fields` vector including dependencies
                    // and carried columns.
                    let different_field = !indexes_field(idx, target.field_id);
                    idx.name == candidate
                        && (different_field
                            || !index_matches_type(
                                idx,
                                self.options.index_type,
                                self.options.params,
                            ))
                }) {
                    candidate = format!("{base_name}_{counter}");
                    counter += 1;
                }
                candidate
            };
            let existing_named_indices = indices
                .iter()
                .filter(|idx| idx.name == index_name)
                .collect::<Vec<_>>();
            if existing_named_indices.iter().any(|idx| {
                // Same rule as above: the query inputs decide identity, not the
                // full `fields` vector.
                !indexes_field(idx, target.field_id)
            }) {
                return Err(Error::index(format!(
                    "Index name '{index_name}' already exists with different fields, \
                    please specify a different name"
                )));
            }
            if !existing_named_indices.is_empty() && !self.replace {
                return Err(Error::index(format!(
                    "Index name '{index_name}' already exists, \
                    please specify a different name or use replace=True"
                )));
            }

            let (segment, observed) = execute_segment(
                &mut self.options,
                self.dataset,
                Some(&index_name),
                artifacts,
                Some(target),
            )
            .await?;
            let index_metadata = segment.into_metadata(&index_name);
            // A generic scalar request only resolves to an implementation here.
            ensure_index_allowed_with_frag_reuse(
                &self.dataset.manifest,
                &indices,
                &index_metadata,
            )?;
            Ok((index_metadata, observed))
        }
        .boxed()
    }

    #[instrument(skip_all)]
    pub(super) async fn execute(mut self) -> Result<IndexMetadata> {
        self.dataset.ensure_published()?;
        let mut artifacts = CommitArtifacts::new();
        let result = self.execute_impl(&mut artifacts).await;
        if result.is_err() {
            artifacts
                .reclaim(
                    &self.dataset.table_state.object_store,
                    &self.dataset.table_state.base,
                )
                .await;
        }
        result
    }

    async fn commit_built_indices(
        &mut self,
        new_indices: Vec<IndexMetadata>,
        removed_indices: Vec<IndexMetadata>,
        local_built_indices: Vec<IndexMetadata>,
        artifacts: &mut CommitArtifacts,
        caller_named_index_dir: bool,
    ) -> Result<()> {
        let read_version = new_indices[0].dataset_version;
        let transaction = TransactionBuilder::new(
            read_version,
            Operation::CreateIndex {
                new_indices,
                removed_indices,
            },
        )
        .transaction_properties(self.transaction_properties.clone())
        .build();

        // A caller-named directory may hold files written outside this call.
        // Ownership of freshly minted directories moves to CommitBuilder, which
        // reclaims them only when publication is confirmed NotPublished.
        let commit_artifacts =
            std::mem::take(artifacts).with_reclaim_minted_index_dirs(!caller_named_index_dir);
        let committed = CommitBuilder::new(Arc::new(self.dataset.clone()))
            .with_artifacts(commit_artifacts)
            .with_local_built_indices(local_built_indices)
            .execute(transaction)
            .await?;
        *self.dataset = committed;
        Ok(())
    }

    async fn execute_impl(&mut self, artifacts: &mut CommitArtifacts) -> Result<IndexMetadata> {
        // Multi-segment FM-Index path: split whole-table builds into fragment groups.
        // Explicit fragment selections stay on the single-segment path.
        if self.options.fragments.is_none()
            && let Some(num_segments) = self.fmindex_num_segments()
            && num_segments > 1
        {
            return self
                .execute_multi_segment_fmindex(num_segments, artifacts)
                .await;
        }

        let caller_named_index_dir = self.options.index_uuid.is_some();
        let can_record_build = self.options.can_record_build();
        let (new_idx, observed) = self
            .execute_uncommitted_impl(artifacts)
            .instrument(tracing::info_span!("execute_uncommitted"))
            .await?;
        let index_uuid = new_idx.uuid;
        let removed_indices = if self.replace {
            load_all_indices(self.dataset)
                .await?
                .iter()
                .filter(|idx| idx.name == new_idx.name)
                .cloned()
                .collect()
        } else {
            vec![]
        };
        let built_indices: Vec<IndexMetadata> = can_record_build
            .then(|| new_idx.clone())
            .into_iter()
            .collect();
        self.commit_built_indices(
            vec![new_idx],
            removed_indices,
            built_indices,
            artifacts,
            caller_named_index_dir,
        )
        .await?;

        // Rebasing may withdraw all query coverage while keeping the committed
        // segment's definition for rebuilding. Include that stored metadata.
        let committed = self
            .dataset
            .load_index_with_purpose(&index_uuid, OpenPurpose::Maintenance)
            .await?
            .ok_or_else(|| {
                Error::internal(format!(
                    "Index with UUID {} not found after commit",
                    index_uuid
                ))
            })?;
        observed.finish();
        Ok(committed)
    }
    /// Extract `num_segments` from FM-Index params if this is an FM-Index build.
    fn fmindex_num_segments(&self) -> Option<u32> {
        let scalar_params = self
            .options
            .params
            .as_any()
            .downcast_ref::<ScalarIndexParams>()?;
        // `IndexType::Scalar` builds whichever plugin `ScalarIndexParams::index_type`
        // names, so a Scalar request for "fm" is an FM-Index build too.
        let is_fmindex = self.options.index_type == IndexType::Fm
            || (self.options.index_type == IndexType::Scalar
                && scalar_params.index_type.eq_ignore_ascii_case("fm"));
        if !is_fmindex {
            return None;
        }
        let params_json = scalar_params.params.as_deref()?;
        let json: serde_json::Value = serde_json::from_str(params_json).ok()?;
        json.get("num_segments")?.as_u64().map(|n| n as u32)
    }

    /// Build FM-Index with multiple segments, each covering a subset of fragments.
    async fn execute_multi_segment_fmindex(
        &mut self,
        num_segments: u32,
        artifacts: &mut CommitArtifacts,
    ) -> Result<IndexMetadata> {
        // Validate column count: same check as execute_uncommitted
        if self.options.columns.len() != 1 {
            return Err(Error::index(
                "Only support building index on 1 column at the moment".to_string(),
            ));
        }

        let column_input = &self.options.columns[0];
        let Some(field_path) = self.dataset.schema().resolve_case_insensitive(column_input) else {
            return Err(Error::index(format!(
                "CreateIndex: column '{column_input}' does not exist"
            )));
        };
        let field = *field_path.last().unwrap();
        let names: Vec<&str> = field_path.iter().map(|f| f.name.as_str()).collect();
        let column = format_field_path(&names);

        let train = if self.options.train {
            self.dataset.count_rows(None).await? > 0
        } else {
            false
        };

        let indices = load_all_indices(self.dataset).await?;
        // Matches execute_uncommitted. Unobservable here, since the only caller
        // consumes the builder.
        let index_name = if let Some(name) = self.name.as_deref() {
            name.to_string()
        } else {
            let column_path = default_index_name(&names);
            let base_name = format!("{column_path}_idx");
            let mut candidate = base_name.clone();
            let mut counter = 2;
            while indices.iter().any(|idx| {
                // Same name-collision rule as `execute_uncommitted_impl`'s
                // default-name loop above in this file.
                let different_field = !indexes_field(idx, field.id);
                idx.name == candidate
                    && (different_field
                        || !index_matches_type(idx, self.options.index_type, self.options.params))
            }) {
                candidate = format!("{base_name}_{counter}");
                counter += 1;
            }
            candidate
        };
        let existing_named_indices = indices
            .iter()
            .filter(|idx| idx.name == index_name)
            .collect::<Vec<_>>();
        if existing_named_indices.iter().any(|idx| {
            // Same rule as above: the query inputs decide identity, not the
            // full `fields` vector.
            !indexes_field(idx, field.id)
        }) {
            return Err(Error::index(format!(
                "Index name '{index_name}' already exists with different fields, \
                please specify a different name"
            )));
        }
        if !existing_named_indices.is_empty() && !self.replace {
            return Err(Error::index(format!(
                "Index name '{index_name}' already exists, \
                please specify a different name or use replace=True"
            )));
        }

        let all_fragment_ids: Vec<u32> = self
            .dataset
            .table_state
            .fragment_bitmap
            .as_ref()
            .iter()
            .collect();
        if !train || all_fragment_ids.is_empty() {
            let segment_uuid = Uuid::new_v4();
            artifacts
                .push_minted_index_dir(self.dataset.indices_dir().join(segment_uuid.to_string()));
            let created_index = build_scalar_index(
                self.dataset,
                &column,
                segment_uuid,
                &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm),
                false,
                None,
                None,
                self.options.progress.clone(),
            )
            .await?;
            let mut metadata = IndexMetadata {
                uuid: segment_uuid,
                name: index_name.clone(),
                fields: vec![field.id],
                covering_fields: vec![],
                dataset_version: self.dataset.manifest.version,
                fragment_bitmap: Some(roaring::RoaringBitmap::new()),
                index_details: Some(Arc::new(created_index.index_details)),
                index_version: created_index.index_version as i32,
                created_at: Some(chrono::Utc::now()),
                base_id: None,
                files: Some(created_index.files),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            };
            metadata.minor_version = written_minor_version(&metadata);
            ensure_index_allowed_with_frag_reuse(&self.dataset.manifest, &indices, &metadata)?;
            let segments = vec![metadata.into_index_segment()?];
            let new_indices =
                build_index_metadata_from_segments(self.dataset, &index_name, field.id, segments)
                    .await?;

            // Collect all same-name indices for removal when replace is set
            let removed_indices = if self.replace {
                existing_named_indices
                    .into_iter()
                    .cloned()
                    .collect::<Vec<_>>()
            } else {
                vec![]
            };

            self.commit_built_indices(new_indices, removed_indices, Vec::new(), artifacts, false)
                .await?;

            let indices = self.dataset.load_indices_by_name(&index_name).await?;
            if let Some(index) = indices.into_iter().next() {
                return Ok(index);
            }
            // A rebase can withdraw all query coverage and leave empty
            // definitions, which tagged query listings omit.
            let indices = load_all_indices_by_name(self.dataset, &index_name).await?;
            return indices.into_iter().next().ok_or_else(|| {
                Error::internal(format!(
                    "FM-Index segments for '{}' not found after commit",
                    index_name
                ))
            });
        }

        let num_segments = (num_segments as usize).min(all_fragment_ids.len()).max(1);
        let chunk_size = all_fragment_ids.len().div_ceil(num_segments);

        let mut segment_metadatas = Vec::with_capacity(num_segments);
        let observed = self.options.observe_build(true)?;
        let progress = observed.progress();
        for chunk in all_fragment_ids.chunks(chunk_size) {
            let fragment_ids = chunk.to_vec();
            let segment_uuid = Uuid::new_v4();
            artifacts
                .push_minted_index_dir(self.dataset.indices_dir().join(segment_uuid.to_string()));
            let created_index = build_scalar_index(
                self.dataset,
                &column,
                segment_uuid,
                &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Fm),
                true,
                Some(fragment_ids.clone()),
                None,
                progress.clone(),
            )
            .await?;

            let mut segment = IndexMetadata {
                uuid: segment_uuid,
                name: index_name.clone(),
                fields: vec![field.id],
                covering_fields: vec![],
                dataset_version: self.dataset.manifest.version,
                fragment_bitmap: Some(fragment_ids.into_iter().collect()),
                index_details: Some(Arc::new(created_index.index_details)),
                index_version: created_index.index_version as i32,
                created_at: Some(chrono::Utc::now()),
                base_id: None,
                files: Some(created_index.files),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            };
            segment.minor_version = written_minor_version(&segment);
            ensure_index_allowed_with_frag_reuse(&self.dataset.manifest, &indices, &segment)?;
            segment_metadatas.push(segment);
        }

        // Convert to IndexSegments and build proper transaction metadata
        let segments = segment_metadatas
            .into_iter()
            .map(IntoIndexSegment::into_index_segment)
            .collect::<Result<Vec<_>>>()?;
        let new_indices =
            build_index_metadata_from_segments(self.dataset, &index_name, field.id, segments)
                .await?;
        let built_indices = new_indices.clone();

        let removed_indices = if self.replace {
            existing_named_indices
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
        } else {
            vec![]
        };

        self.commit_built_indices(
            new_indices,
            removed_indices,
            built_indices,
            artifacts,
            false,
        )
        .await?;

        let indices = self.dataset.load_indices_by_name(&index_name).await?;
        let committed = if let Some(index) = indices.into_iter().next() {
            index
        } else {
            // A rebase can withdraw all query coverage and leave empty
            // definitions, which tagged query listings omit.
            let indices = load_all_indices_by_name(self.dataset, &index_name).await?;
            indices.into_iter().next().ok_or_else(|| {
                Error::internal(format!(
                    "FM-Index segments for '{}' not found after commit",
                    index_name
                ))
            })?
        };
        observed.finish();
        Ok(committed)
    }
}

/// Whether `index` answers queries on `field_id` alone. An index whose
/// declaration this build cannot resolve answers for no field, but it still
/// holds its name.
fn indexes_field(index: &IndexMetadata, field_id: i32) -> bool {
    input_field_ids(index).is_ok_and(|inputs| inputs.as_ref() == [field_id])
}

// "fts" is an alias for the "inverted" plugin.
fn scalar_plugin_name(name: &str) -> &str {
    if name.eq_ignore_ascii_case("fts") {
        "inverted"
    } else {
        name
    }
}

/// Returns true if an existing `IndexMetadata` matches the given type
fn index_matches_type(
    idx: &IndexMetadata,
    index_type: IndexType,
    params: &dyn IndexParams,
) -> bool {
    let Some(d) = &idx.index_details else {
        // Fallback for legacy indexes, assume we are not trying to change the type
        return true;
    };
    // When index_type is Scalar the actual type is carried in ScalarIndexParams as a
    // plugin name string (e.g. "zonemap").  The registry uses the same normalization
    // for type_url lookup: lowercase the last path segment and strip "indexdetails".
    // Compare directly instead of going through IndexType so this path stays valid
    // as we move away from the IndexType enum.
    if index_type == IndexType::Scalar
        && let Some(scalar_params) = params.as_any().downcast_ref::<ScalarIndexParams>()
    {
        // "fts" is accepted as an alias of "inverted", the plugin name derived
        // from the committed index's details type.
        let normalized = lance_index::registry::normalize_plugin_name(&scalar_params.index_type);
        return scalar_plugin_name(&normalized) == plugin_name_from_details_url(&d.type_url);
    }

    index_type.matches_details(d)
}

fn is_builtin_vector_index(index_type: IndexType, params: &dyn IndexParams) -> bool {
    params.index_name() == LANCE_VECTOR_INDEX
        && matches!(
            index_type,
            IndexType::Vector
                | IndexType::IvfPq
                | IndexType::IvfSq
                | IndexType::IvfFlat
                | IndexType::IvfRq
                | IndexType::IvfHnswFlat
                | IndexType::IvfHnswPq
                | IndexType::IvfHnswSq
                | IndexType::IvfHnswRq
        )
        && params.as_any().is::<VectorIndexParams>()
}

/// Whether there is enough data to train, as opposed to recording the
/// definition and training later.
///
/// A quantizer needs one row per code to train at all, and IVF centroids not
/// supplied need one vector. Below that the answer is the same as `train=false`: keep the
/// definition, cover no rows, and leave `optimize_indices` to train it once
/// the column fills.
///
/// A vector index is measured in non-null vectors, since a column of nulls
/// trains nothing; every other type is satisfied by any row.
async fn should_train_index(
    dataset: &Dataset,
    train: bool,
    vector_fragments: Option<&[u32]>,
    minimum_rows: Option<usize>,
    column: &str,
) -> Result<bool> {
    if !train {
        return Ok(false);
    }

    if dataset.table_state.fragment_bitmap.is_empty() {
        return Ok(false);
    }

    // A fragment subset is a caller-driven segment build: the caller chose the
    // fragments, often supplies the IVF model, and owns the row math. Only
    // whole-table builds fall back to a definition-only index.
    if let Some(fragment_ids) = vector_fragments {
        dataset.get_fragments_from_ids(fragment_ids)?;
        return Ok(true);
    }

    // A vector index counts vectors, since rows can hold none; every other
    // index type is satisfied by any row at all.
    let Some(minimum) = minimum_rows else {
        return Ok(dataset.count_rows(None).await? > 0);
    };
    super::vector::has_vectors_to_train(dataset, column, minimum).await
}

fn vector_params_have_precomputed_ivf(params: &VectorIndexParams) -> bool {
    matches!(
        params.stages.first(),
        Some(StageParams::Ivf(ivf_params)) if ivf_params.centroids.is_some()
    )
}

fn effective_vector_fragments(dataset: &Dataset, fragments: Option<&[u32]>) -> Option<Vec<u32>> {
    let fragments = Dataset::normalize_fragment_ids(fragments?);
    let fragment_bitmap: roaring::RoaringBitmap = fragments.iter().copied().collect();
    (fragment_bitmap != *dataset.table_state.fragment_bitmap).then_some(fragments)
}

/// Validate that a user-supplied `index_uuid` is permitted for this build.
pub(super) fn ensure_index_uuid_allowed(
    index_type: IndexType,
    params: &dyn IndexParams,
    fragments: Option<&[u32]>,
    index_uuid: Option<&Uuid>,
) -> Result<()> {
    if fragments.is_none() || index_uuid.is_none() {
        return Ok(());
    }
    let scalar_params = if index_type == IndexType::Scalar {
        params.as_any().downcast_ref::<ScalarIndexParams>()
    } else {
        None
    };
    let wrapped_target = scalar_params
        .filter(|params| params.index_type.eq_ignore_ascii_case("json"))
        .and_then(|params| params.params.as_deref())
        .and_then(lance_index::scalar::json::json_wrapped_target_type);
    let scalar_index_type = wrapped_target
        .as_deref()
        .or_else(|| scalar_params.map(|params| params.index_type.as_str()))
        .map(scalar_plugin_name);

    let unsafe_distributed_type = [
        IndexType::Bitmap,
        IndexType::BTree,
        IndexType::RTree,
        IndexType::NGram,
        IndexType::LabelList,
        IndexType::Inverted,
    ]
    .into_iter()
    .find(|&candidate| {
        candidate == index_type
            || scalar_index_type.is_some_and(|name| {
                BuiltinIndexType::try_from(candidate)
                    .is_ok_and(|builtin| name.eq_ignore_ascii_case(builtin.as_str()))
            })
    });

    if let Some(index_type) = unsafe_distributed_type {
        return Err(Error::invalid_input(format!(
            "index_uuid is no longer accepted for {index_type} distributed index builds; \
                 segment UUIDs are generated by Lance and returned in the index metadata."
        )));
    }

    Ok(())
}

impl<'a> IntoFuture for CreateIndexBuilder<'a> {
    type Output = Result<IndexMetadata>;
    type IntoFuture = BoxFuture<'a, Result<IndexMetadata>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.execute())
    }
}

#[cfg(test)]
mod tests {
    use crate::index::test_util::create::create_text_batch;
    mod staged_tagged;

    use super::*;
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

    use arrow::datatypes::Int32Type;
    use arrow_array::cast::AsArray;
    use arrow_array::{Array, RecordBatchIterator, RecordBatchReader};

    use datafusion::common::ScalarValue;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::utils::{address::RowAddress, tempfile::TempStrDir};
    use lance_datagen::{self};
    use lance_index::optimize::OptimizeOptions;

    use lance_index::scalar::{
        AnyQuery, FullTextSearchQuery, SargableQuery, SearchResult,
        inverted::tokenizer::InvertedIndexParams,
    };

    use std::sync::Arc;
    use tracing_subscriber::Layer;

    /// A failed `execute_uncommitted` must not consume the requested index
    /// name: the method takes `&mut self`, so a caller can hold the builder and
    /// retry, and a retry that lost the name commits under `<column>_idx`.
    #[tokio::test]
    async fn test_failed_execute_uncommitted_preserves_name() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let batch = create_text_batch(0, 10);
        let batches = RecordBatchIterator::new(vec![Ok(batch)], create_text_batch(0, 1).schema());
        let mut dataset = Dataset::write(batches, &dataset_uri, None).await.unwrap();

        let params = InvertedIndexParams::default();
        dataset
            .create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("retry_idx".to_string())
            .execute()
            .await
            .unwrap();

        // replace defaults to false, so the duplicate name is rejected. That
        // rejection happens after the name is read, which is the point.
        let mut builder = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("retry_idx".to_string());
        let error = builder.execute_uncommitted().await.unwrap_err();
        assert!(
            error.to_string().contains("already exists"),
            "the build must fail on the duplicate name, which is downstream of \
             the name read; got {error}"
        );

        assert_eq!(builder.name.as_deref(), Some("retry_idx"));

        // The retry a caller would make. Losing the name here would commit a
        // second index called text_idx instead of replacing retry_idx.
        builder.replace(true).execute().await.unwrap();
        let names = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|idx| idx.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(names, ["retry_idx"], "the retry must reuse the name");
    }
}
