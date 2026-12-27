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
use futures::StreamExt;
use futures::{FutureExt, future::BoxFuture};
use lance_arrow::dictionary::trim_batch_dictionaries;
use lance_core::datatypes::format_field_path;
use lance_core::memory::ObservedOperation;
use lance_index::is_system_index;
use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
use lance_index::resources::{
    FtsMemoryLimit, IndexBuildOptions,
    admission::{process_index_build_coordinator, resolve_index_build_options},
};
use lance_index::{IndexParams, IndexType, registry::plugin_name_from_details_url};
use lance_index::{
    metrics::NoOpMetricsCollector,
    scalar::{
        BuiltinIndexType, LANCE_SCALAR_INDEX, ScalarIndexParams,
        inverted::tokenizer::InvertedIndexParams,
    },
};
use lance_io::storage::{Path, Storage, join_relative_path};
use lance_table::format::{
    ColumnGroupDefinition, IndexFile, IndexMetadata, content_digest_of, digest_index_file_stream,
    digest_index_files, list_index_files_with_sizes, top_level_owner_map,
};
use lance_table_runtime::commit::BaseArtifactPath;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::IntoFuture,
    sync::Arc,
};
use tracing::{Instrument, instrument, warn};
use uuid::Uuid;

use arrow_array::{RecordBatchIterator, RecordBatchReader};
use datafusion::physical_plan::SendableRecordBatchStream;
use lance_datafusion::utils::reader_to_stream;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
/// Generate default index name from field path.
///
/// Joins field names with `.` to create the base index name.
/// For example: `["meta-data", "user-id"]` -> `"meta-data.user-id"`
fn default_index_name(fields: &[&str]) -> String {
    if fields.iter().any(|f| f.contains('.')) {
        format_field_path(fields)
    } else {
        fields.join(".")
    }
}

fn resolved_inverted_params(params: &ScalarIndexParams) -> Result<InvertedIndexParams> {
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

pub(super) fn scalar_params_from_inverted(
    params: &InvertedIndexParams,
) -> Result<ScalarIndexParams> {
    Ok(ScalarIndexParams::new("inverted".to_string()).with_params(&params.to_training_json()?))
}

struct ResolvedSegmentTarget {
    column: String,
    field_id: i32,
    default_name_prefix: String,
    inverted_params: Option<InvertedIndexParams>,
}

/// Shared build configuration for [`CreateIndexBuilder`] and [`IndexSegmentBuilder`].
struct IndexBuildRequest<'a> {
    columns: Vec<String>,
    index_type: IndexType,
    params: &'a dyn IndexParams,
    train: bool,
    fragments: Option<Vec<u32>>,
    index_uuid: Option<Uuid>,
    preprocessed_data: Option<(SendableRecordBatchStream, TrainingCriteria)>,
    progress: Arc<dyn IndexBuildProgress>,
    resource_options: IndexBuildOptions,
    /// `None` when the build is part of an operation it would misreport.
    memory_operation: Option<ObservedOperation>,
    /// Skips checks that only new indexes must pass (see [`InvertedIndexParams::validate_for_creation`]).
    is_copy_of_existing: bool,
}

impl<'a> IndexBuildRequest<'a> {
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
            resource_options: IndexBuildOptions::default(),
            memory_operation: Some(ObservedOperation::CreateIndex),
            is_copy_of_existing: false,
        }
    }

    fn check_build_resources(&self) -> Result<()> {
        self.resource_options.validate()?;
        let coordinator = process_index_build_coordinator();
        if !self.resource_options.is_bounded() && coordinator.is_none() {
            return Ok(());
        }
        let params = self.params.as_any();
        let memory_limit_mb = if self.index_type == IndexType::Inverted
            && let Some(params) = params.downcast_ref::<InvertedIndexParams>()
        {
            params
                .explicit_memory_limit_mb()
                .map(|limit| {
                    usize::try_from(limit).map_err(|_| {
                        Error::invalid_input(format!(
                            "FTS memory_limit_mb={limit} does not fit usize"
                        ))
                    })
                })
                .transpose()?
        } else if let Some(params) = params.downcast_ref::<ScalarIndexParams>()
            && (self.index_type == IndexType::Inverted
                || (self.index_type == IndexType::Scalar
                    && scalar_plugin_name(&params.index_type).eq_ignore_ascii_case("inverted")))
        {
            FtsMemoryLimit::parse(params.params.as_deref().unwrap_or("{}"))?.memory_limit_mb
        } else {
            None
        };
        let options = self
            .resource_options
            .clone()
            .with_fts_memory_limit_mb(memory_limit_mb)?;
        resolve_index_build_options(options, coordinator.as_deref())?
            .require_unbounded(&format!("{} create", self.index_type))
    }

    fn with_preprocessed_data(self, reader: Box<dyn RecordBatchReader + Send + 'static>) -> Self {
        // Arrow panics on a dictionary with more entries than its keys address when a trainer
        // combines or sorts the rows.
        let schema = reader.schema();
        let batches = reader.map(|batch| batch.map(trim_batch_dictionaries));
        self.with_preprocessed_stream(
            reader_to_stream(Box::new(RecordBatchIterator::new(batches, schema))),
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
        .map(|resolved| format_field_path(&[&resolved.root_column]))
        .unwrap_or_else(|| column_input.to_string());
    // Use case-insensitive lookup for both simple and nested paths.
    // resolve_case_insensitive tries exact match first, then falls back to case-insensitive.
    let Some(field_path) = schema.resolve_case_insensitive(&lookup_column) else {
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
    if let Some(params) = params.as_any().downcast_ref::<VectorIndexParams>() {
        super::vector::utils::validate_vector_index(
            params.index_type(),
            params.metric_type,
            &field.data_type(),
        )?;
    }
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
    options: IndexBuildRequest<'a>,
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
            options: IndexBuildRequest::new(columns, index_type, params),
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

    /// Set operation limits in bytes. Staged segment builds currently refuse
    /// configured limits before beginning training.
    ///
    /// ```
    /// # use lance::{Dataset, IndexBuildOptions};
    /// # use lance::index::DatasetIndexExt;
    /// # use lance_index::{IndexType, scalar::ScalarIndexParams};
    /// # fn example(dataset: &Dataset) {
    /// let params = ScalarIndexParams::default();
    /// let segment = dataset
    ///     .index_segment_builder(&["id"], IndexType::BTree, &params)
    ///     .with_index_build_options(IndexBuildOptions {
    ///         memory_limit_bytes: Some(256 * 1024 * 1024),
    ///         ..Default::default()
    ///     });
    /// # }
    /// ```
    pub fn with_index_build_options(mut self, options: IndexBuildOptions) -> Self {
        self.options.resource_options = options;
        self
    }

    /// Build the uncommitted physical [`IndexSegment`] without mutating or
    /// committing to the dataset.
    #[instrument(skip_all)]
    pub async fn execute(mut self) -> Result<IndexSegment> {
        self.options.check_build_resources()?;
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
            reclaim_index_build_artifacts(self.dataset, artifacts).await;
        }
        let (segment, observed) = result?;
        observed.finish();
        Ok(segment)
    }
}

/// Whether an index directory already holds objects on `store`.
///
/// This is the write-before guard for a fresh column-group layout segment: a
/// server-generated UUID must land in a directory that does not exist yet. A
/// directory with any object is treated as existing; a missing directory
/// (NotFound listing) is free, and any other error fails closed.
async fn index_dir_has_objects(store: &Storage, dir: &Path) -> Result<bool> {
    let mut stream = store.list(Some(dir));
    match stream.next().await {
        Some(Ok(_)) => Ok(true),
        Some(Err(error)) => match Error::from(error) {
            Error::NotFound { .. } => Ok(false),
            other => Err(other),
        },
        None => Ok(false),
    }
}

/// Mint a server-generated index UUID whose target directory does not exist.
///
/// The column-group layout never overwrites an existing index directory and
/// never lets a caller choose a UUID for a new segment. A random collision with
/// an existing directory is simply retired by drawing again (a bounded number
/// of times), rather than failed, so a crashed prior build that left a partial
/// directory behind does not block a retry.
async fn mint_fresh_index_uuid(dataset: &Dataset) -> Result<Uuid> {
    for _ in 0..8 {
        let candidate = Uuid::new_v4();
        let (store, dir) = dataset.new_index_location(candidate);
        if !index_dir_has_objects(store.as_ref(), &dir).await? {
            return Ok(candidate);
        }
        warn!(
            index_uuid = %candidate,
            index_dir = %dir,
            "server-generated index UUID collided with an existing index directory; drawing again"
        );
    }
    Err(Error::internal(
        "failed to mint a fresh server-generated index UUID: eight random candidates all \
         collided with existing index directories",
    ))
}

/// Read a new segment's written files back and pin its content identity.
///
/// Used by maintenance paths (optimize/merge) that assemble new metadata after
/// the files are already on storage: on the column-group layout every new
/// segment -- root/global and group-owned -- must record each file's
/// BLAKE3-256 digest and the matching `content_digest` before it is committed.
pub async fn complete_index_metadata_digests(
    dataset: &Dataset,
    metadata: &mut IndexMetadata,
) -> Result<()> {
    let uuid = metadata.uuid;
    let Some(files) = metadata.files.as_mut() else {
        return Err(Error::invalid_input(format!(
            "column-group layout requires new index '{}' (segment {}) to persist its files with \
             content digests, but the writer recorded no file list",
            metadata.name, uuid
        )));
    };
    let (store, dir) = dataset.new_index_location(uuid);
    digest_index_files(store.as_ref(), &dir, files).await?;
    metadata.content_digest = Some(content_digest_of(files)?);
    Ok(())
}

/// Record the directory a server-generated index UUID will be written into so a
/// returned build error can remove exactly that directory.
///
/// A base-local build (`index_write_target`) writes through a registered base's
/// object store, so its minted directory is recorded with that base. Root
/// builds keep the legacy root-only record. Caller-supplied UUIDs are never
/// recorded: their directory may hold files written outside this call or be
/// reused by a caller retry.
fn record_minted_index_dir(dataset: &Dataset, artifacts: &mut CommitArtifacts, index_id: Uuid) {
    let dir = dataset.new_index_dir(index_id);
    match dataset.index_write_target.as_ref() {
        Some((base_id, _, _)) => {
            artifacts.push_minted_index_dir_on_base(BaseArtifactPath::on_base(*base_id, dir))
        }
        None => artifacts.push_minted_index_dir(dir),
    }
}

/// Best-effort removal of index directories an aborted build created, resolving
/// each directory through the store of the base that holds it.
///
/// A base-local build must not be reclaimed through the root store: the
/// directory does not exist there, and a same-key object on another base must
/// never be touched. A base whose store binding cannot be resolved is left for
/// the per-base GC instead of being deleted through the wrong store. Callers
/// must only invoke this after the build returned an error; a dropped build
/// future deliberately leaves its partial directory for GC.
async fn reclaim_index_build_artifacts(dataset: &Dataset, artifacts: CommitArtifacts) {
    if artifacts.is_empty() {
        return;
    }
    let mut targets: HashMap<u32, (Arc<Storage>, Path)> = HashMap::new();
    for artifact in &artifacts.base_minted_index_dirs {
        let Some(base_id) = artifact.base_id else {
            continue;
        };
        if targets.contains_key(&base_id) {
            continue;
        }
        let resolved = async {
            let store = dataset.storage(Some(base_id)).await?;
            let dir = dataset.index_dir_for_base(Some(base_id))?;
            Ok::<_, Error>((store, dir))
        }
        .await;
        match resolved {
            Ok(target) => {
                targets.insert(base_id, target);
            }
            Err(error) => {
                warn!(
                    base_id,
                    %error,
                    "cannot resolve base store to reclaim index build artifacts; leaving them for per-base GC"
                );
            }
        }
    }
    artifacts
        .reclaim_with_base_targets(
            &dataset.table_state.storage,
            &dataset.table_state.base,
            &targets,
        )
        .await;
}

fn execute_segment<'a>(
    options: &'a mut IndexBuildRequest<'_>,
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
            && !dataset.fragment_bitmap().is_empty()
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

        // The column-group layout mints every new segment UUID on the server,
        // refuses caller-supplied UUIDs, and refuses to write into an index
        // directory that already exists (no overwrite, no delete, no reuse).
        // Legacy (L0) builds keep the upstream caller-UUID and staged-build
        // behavior.
        let column_group_layout = dataset.manifest.has_column_groups();
        if column_group_layout && options.index_uuid.is_some() {
            return Err(Error::not_supported(format!(
                "caller-supplied index UUIDs are not supported on the column-group layout \
                 (index '{}'): a new segment always receives a server-generated UUID, and a \
                 committed segment UUID may only be reused for a same-content relocation. \
                 Remove the index_uuid argument or keep the table in the legacy layout.",
                name_hint.unwrap_or(column)
            )));
        }
        let index_id = if let Some(uuid) = options.index_uuid {
            uuid
        } else if column_group_layout {
            mint_fresh_index_uuid(dataset).await?
        } else {
            Uuid::new_v4()
        };
        let index_dir = dataset.new_index_dir(index_id);
        if options.index_uuid.is_none() {
            if column_group_layout {
                let (store, dir) = dataset.new_index_location(index_id);
                if index_dir_has_objects(store.as_ref(), &dir).await? {
                    return Err(Error::invalid_input(format!(
                        "index directory '{}' for server-generated index UUID {index_id} already \
                         exists; the column-group layout does not overwrite, delete, or reuse an \
                         existing index directory. Retry the build, which mints a new UUID, or \
                         inspect the directory with cleanup",
                        dir
                    )));
                }
            }
            record_minted_index_dir(dataset, artifacts, index_id);
        } else if dataset
            .table_state
            .storage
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
                let (index_store, index_dir) = dataset.new_index_location(index_id);
                let files = list_index_files_with_sizes(index_store.as_ref(), &index_dir).await?;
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

        let (created_index_details, created_index_version, mut created_index_files) = created_index;
        if column_group_layout {
            // Read each freshly written file back and record its BLAKE3-256
            // digest, so a column-group layout write never depends on the
            // caller or the index writer to supply content identity.
            let (store, dir) = dataset.new_index_location(output_index_uuid);
            digest_index_files(store.as_ref(), &dir, &mut created_index_files).await?;
        }
        let fields =
            fields_with_dependencies(dataset.schema(), &[target.field_id], &created_index_details)?;
        let fragment_bitmap: Vec<u32> = if train {
            match &options.fragments {
                Some(fragment_ids) => fragment_ids.clone(),
                None => dataset.fragment_bitmap().as_ref().iter().collect(),
            }
        } else {
            Vec::new()
        };
        let details = Arc::new(created_index_details);
        let index_version = created_index_version as i32;
        let minor_version = written_minor_version_for_segment(index_version, &details);
        // A segment's files were written to the installed write target (a
        // registered base) or the dataset root. Publish that placement with
        // the segment so later metadata construction lists the right store.
        let segment_base_id = dataset
            .index_write_target
            .as_ref()
            .map(|(base_id, _, _)| *base_id);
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
        .with_minor_version(minor_version)
        .with_base_id(segment_base_id);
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

/// How a build decides the column group that owns the index it creates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum IndexOwnerRequest {
    /// Infer ownership from the complete dependency set: a build pinned to a
    /// base is owned by the single group whose members cover it, and a root
    /// build stays root/global. This is the default and the
    /// `create_index_on_base` rule.
    #[default]
    Auto,
    /// Explicit root/global ownership, set by `column_group_id(None)`.
    Global,
    /// Explicit group ownership, set by `column_group_id(Some(g))` or
    /// `Dataset::create_group_index`.
    Group(u32),
}

pub struct CreateIndexBuilder<'a> {
    dataset: &'a mut Dataset,
    options: IndexBuildRequest<'a>,
    name: Option<String>,
    replace: bool,
    /// Transaction properties to store with this commit.
    transaction_properties: Option<Arc<HashMap<String, String>>>,
    /// Target base for index files; metadata gets the same `base_id`.
    index_base: Option<u32>,
    /// How the owning column group is decided.
    owner_request: IndexOwnerRequest,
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
            options: IndexBuildRequest::new(columns, index_type, params),
            name: None,
            replace: false,
            transaction_properties: None,
            index_base: None,
            owner_request: IndexOwnerRequest::Auto,
        }
    }

    /// Set execution limits in bytes for the entire build.
    ///
    /// Dataset build routes currently refuse these limits before starting work.
    /// The FTS worker memory setting in MiB conflicts with an explicit operation
    /// memory limit. With no operation limits or process policy, that setting
    /// continues to tune the existing FTS worker.
    ///
    /// ```
    /// # use lance::{Dataset, IndexBuildOptions};
    /// # use lance::index::CreateIndexBuilder;
    /// # use lance_index::{IndexType, scalar::ScalarIndexParams};
    /// # fn example(dataset: &mut Dataset) {
    /// let params = ScalarIndexParams::default();
    /// let builder = CreateIndexBuilder::new(dataset, &["value"], IndexType::BTree, &params)
    ///     .with_index_build_options(IndexBuildOptions {
    ///         memory_limit_bytes: Some(256 * 1024 * 1024),
    ///         ..Default::default()
    ///     });
    /// # }
    /// ```
    pub fn with_index_build_options(mut self, options: IndexBuildOptions) -> Self {
        self.options.resource_options = options;
        self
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

    /// Store the index files on a registered `is_dataset_root=false` base and
    /// stamp `base_id` into the index metadata. The build routes its writers to
    /// that base. Ownership is decided separately:
    /// see [`Self::column_group_id`].
    ///
    /// `None` keeps the dataset root. A `true` (`is_dataset_root=true`) base is
    /// rejected: the column-group layout never writes index files into one.
    pub fn base_id(mut self, base_id: Option<u32>) -> Self {
        self.index_base = base_id;
        self
    }

    /// Set the owning column group explicitly.
    ///
    /// `Some(g)` requires group `g` to exist, the complete dependency set of
    /// the built index (key, covering and plugin dependencies; nested fields
    /// through their top-level ancestor) to belong to `g`, and the placement to
    /// be legal: a non-root group's index must sit on a registered
    /// `is_dataset_root=false` base (its group's base or an explicit fast
    /// base), while a root group may stay at the dataset root or use a false
    /// base. `None` forces root/global ownership, overriding the automatic
    /// single-group inference of a base-pinned build.
    ///
    /// Not calling this keeps the automatic rule: a build pinned with
    /// [`Self::base_id`] is owned by the single group covering its complete
    /// dependency set, and a root build stays root/global.
    pub fn column_group_id(mut self, group_id: Option<u32>) -> Self {
        self.owner_request = match group_id {
            Some(group_id) => IndexOwnerRequest::Group(group_id),
            None => IndexOwnerRequest::Global,
        };
        self
    }

    /// Install the temporary index write target for a base-local build.
    ///
    /// Returns the previous target to restore after the build. When the target
    /// is already installed for the same base (for example, from
    /// `Dataset::create_index_on_base`), leaves it in place.
    async fn install_base_write_target(
        &mut self,
    ) -> Result<Option<Option<(u32, Arc<Storage>, Path)>>> {
        let Some(base_id) = self.index_base else {
            return Ok(None);
        };
        // Base-local builds have no staged-coverage protection yet, and
        // reusing a caller-named directory on a base could overwrite another
        // build's files. Server-generated UUIDs are always fresh; caller UUIDs
        // on a base are rejected until the write-side guard exists.
        if self.options.index_uuid.is_some() {
            return Err(Error::not_supported(
                "caller-supplied index UUIDs are not supported for base-local index builds; \
                 build with a server-generated UUID or on the dataset root",
            ));
        }
        ensure_target_index_base(self.dataset, base_id)?;
        if self
            .dataset
            .index_write_target
            .as_ref()
            .is_some_and(|(current, _, _)| *current == base_id)
        {
            return Ok(None);
        }
        let store = self.dataset.storage(Some(base_id)).await?;
        let dir = self.dataset.index_dir_for_base(Some(base_id))?;
        let previous = self.dataset.index_write_target.take();
        self.dataset.index_write_target = Some((base_id, store, dir));
        Ok(Some(previous))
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

    /// Validate what can be checked before the build writes any files: the
    /// requested owner exists, the placement is legal for it, and the requested
    /// columns belong to the group. Covering and plugin dependencies only become
    /// known once the segment is built, so [`resolve_index_owner`] checks the
    /// complete dependency set again before commit.
    fn validate_owner_request_before_build(&self) -> Result<()> {
        let IndexOwnerRequest::Group(group_id) = self.owner_request else {
            return Ok(());
        };
        let definition = group_definition_for_index(self.dataset, group_id)?;
        if !base_conforms_to_group(&definition, self.index_base) {
            return Err(Error::invalid_input(format!(
                "index target base is the dataset root, but column group {group_id} has data \
                 base {}; a group-owned index of a non-root group must be placed on an explicit \
                 registered is_dataset_root=false base (its group's base or an explicit fast \
                 base)",
                describe_index_base(definition.base_id)
            )));
        }
        let owners = top_level_owner_map(&self.dataset.schema().fields);
        let mut column_fields = Vec::with_capacity(self.options.columns.len());
        for column in &self.options.columns {
            let field = self
                .dataset
                .schema()
                .field(column.as_str())
                .ok_or_else(|| Error::invalid_input(format!("column `{column}` not found")))?;
            column_fields.push(field.id);
        }
        let (mapped, unmapped) = IndexMetadata::dependency_owners(&owners, &column_fields, &[]);
        if let Some(field_id) = unmapped.first() {
            return Err(Error::invalid_input(format!(
                "index column field {field_id} is not a schema field and cannot be covered by \
                 column group {group_id}"
            )));
        }
        if let Some((field_id, top_level)) = mapped
            .iter()
            .copied()
            .find(|(_, top_level)| !definition.field_ids.contains(top_level))
        {
            return Err(Error::invalid_input(format!(
                "index column field {field_id} (top-level field {top_level}) is not a member of \
                 column group {group_id} (members {:?}); an index explicitly owned by a group \
                 may only depend on that group's fields",
                definition.field_ids
            )));
        }
        Ok(())
    }

    /// Build an index without committing it. A successful result transfers its
    /// files to the caller. On a returned build error, Lance makes a best-effort
    /// attempt to remove directories whose UUIDs it generated for this call.
    /// Caller-supplied UUIDs and cancelled builds remain for dataset cleanup.
    #[instrument(skip_all)]
    pub async fn execute_uncommitted(&mut self) -> Result<IndexMetadata> {
        self.options.check_build_resources()?;
        if self.dataset.manifest.has_column_groups() {
            return Err(Error::not_supported(
                "create_index_uncommitted is not supported on the column-group layout: an \
                 uncommitted build bypasses the server-generated UUID, absent-target-directory \
                 and content-digest guarantees new segments must satisfy. Commit the index \
                 directly, or keep the table in the legacy layout.",
            ));
        }
        self.validate_owner_request_before_build()?;
        let previous_target = self.install_base_write_target().await?;
        let mut artifacts = CommitArtifacts::new();
        let can_record_build = self.options.can_record_build();
        let result = async {
            let (mut index, observed) = self.execute_uncommitted_impl(&mut artifacts).await?;
            index.base_id = self.index_base;
            if can_record_build {
                super::provenance::record_built_coverage(self.dataset, &index).await?;
            }
            Ok::<_, Error>((index, observed))
        }
        .await;
        if result.is_err() {
            reclaim_index_build_artifacts(self.dataset, artifacts).await;
        }
        if let Some(previous) = previous_target {
            self.dataset.index_write_target = previous;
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
            let mut index_metadata = segment.into_metadata(&index_name);
            index_metadata.base_id = self.index_base;
            if self.dataset.manifest.has_column_groups()
                && let Some(files) = index_metadata.files.as_deref()
            {
                // The files were digested while the segment was built; pin the
                // segment's content identity before it is published.
                index_metadata.content_digest = Some(content_digest_of(files)?);
            }
            // Ownership is explicit and independent of placement: an explicit
            // owner request is checked against the complete dependency set, an
            // unowned base-pinned build belongs to the single group covering
            // it, and a root build stays `None` (root/global) even when its
            // columns belong to a group.
            index_metadata.column_group_id = resolve_index_owner(
                &*self.dataset,
                &index_metadata,
                self.owner_request,
                self.index_base,
            )?;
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
    async fn execute(mut self) -> Result<IndexMetadata> {
        self.options.check_build_resources()?;
        self.dataset.ensure_published()?;
        self.validate_owner_request_before_build()?;
        let previous_target = self.install_base_write_target().await?;
        let mut artifacts = CommitArtifacts::new();
        let result = self.execute_impl(&mut artifacts).await;
        if result.is_err() {
            reclaim_index_build_artifacts(self.dataset, artifacts).await;
        }
        if let Some(previous) = previous_target {
            self.dataset.index_write_target = previous;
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

        let all_fragment_ids: Vec<u32> = self.dataset.fragment_bitmap().as_ref().iter().collect();
        if !train || all_fragment_ids.is_empty() {
            let column_group_layout = self.dataset.manifest.has_column_groups();
            let segment_uuid = if column_group_layout {
                mint_fresh_index_uuid(self.dataset).await?
            } else {
                Uuid::new_v4()
            };
            record_minted_index_dir(self.dataset, artifacts, segment_uuid);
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
                base_id: self.index_base,
                files: Some(created_index.files),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
                column_group_id: None,
                content_digest: None,
            };
            metadata.minor_version = written_minor_version(&metadata);
            ensure_index_allowed_with_frag_reuse(&self.dataset.manifest, &indices, &metadata)?;
            let segments = vec![metadata.into_index_segment()?];
            // `build_index_metadata_from_segments` lists each segment from its
            // recorded base and, on the column-group layout, pins the file
            // list, per-file digests and `content_digest` from storage.
            let mut new_indices =
                build_index_metadata_from_segments(self.dataset, &index_name, field.id, segments)
                    .await?;
            for index in &mut new_indices {
                index.base_id = self.index_base;
                index.column_group_id = resolve_index_owner(
                    &*self.dataset,
                    index,
                    self.owner_request,
                    self.index_base,
                )?;
            }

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
        let column_group_layout = self.dataset.manifest.has_column_groups();
        for chunk in all_fragment_ids.chunks(chunk_size) {
            let fragment_ids = chunk.to_vec();
            let segment_uuid = if column_group_layout {
                mint_fresh_index_uuid(self.dataset).await?
            } else {
                Uuid::new_v4()
            };
            record_minted_index_dir(self.dataset, artifacts, segment_uuid);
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
                base_id: self.index_base,
                files: Some(created_index.files),
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
                column_group_id: None,
                content_digest: None,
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
        // `build_index_metadata_from_segments` lists each segment from its
        // recorded base and, on the column-group layout, pins the file list,
        // per-file digests and `content_digest` from storage.
        let mut new_indices =
            build_index_metadata_from_segments(self.dataset, &index_name, field.id, segments)
                .await?;
        for index in &mut new_indices {
            index.base_id = self.index_base;
            index.column_group_id =
                resolve_index_owner(&*self.dataset, index, self.owner_request, self.index_base)?;
        }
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

    if dataset.fragment_bitmap().is_empty() {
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
    (fragment_bitmap != **dataset.fragment_bitmap()).then_some(fragments)
}

/// Validate that a user-supplied `index_uuid` is permitted for this build.
fn ensure_index_uuid_allowed(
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

/// Describe an index placement base for diagnostics.
fn describe_index_base(base_id: Option<u32>) -> String {
    match base_id {
        None => "the dataset root".to_string(),
        Some(base_id) => format!("base {base_id}"),
    }
}

/// Require the column-group layout before an operation names a group owner.
fn ensure_column_group_layout(dataset: &Dataset, operation: &str) -> Result<()> {
    if !dataset.manifest.has_column_groups() {
        return Err(Error::invalid_input(format!(
            "{operation} requires the column-group layout, but this dataset has no column \
             groups; keep the table in the legacy layout or create column groups first"
        )));
    }
    Ok(())
}

/// Look up the column-group definition that owns an explicitly requested index.
fn group_definition_for_index(dataset: &Dataset, group_id: u32) -> Result<ColumnGroupDefinition> {
    ensure_column_group_layout(dataset, "creating a group-owned index")?;
    dataset.manifest.group_by_id(group_id)?.ok_or_else(|| {
        Error::invalid_input(format!(
            "column group {group_id} does not exist on this dataset; cannot create an index \
             owned by it"
        ))
    })
}

/// Whether `base_id` is a legal placement for an index owned by `definition`.
///
/// Ownership and placement are independent: a group-owned index may sit on any
/// registered `is_dataset_root=false` base (its group's data base, or an
/// explicit fast base), which the target-base checks have already validated. A
/// root group may also keep the index at the dataset root. A non-root group has
/// no root placement: its index must name a false base explicitly.
fn base_conforms_to_group(definition: &ColumnGroupDefinition, base_id: Option<u32>) -> bool {
    definition.base_id.is_none() || base_id.is_some()
}

/// Resolve the owning column group of a freshly built index segment and
/// validate it against the complete dependency set and placement rules.
///
/// The dependency set is `fields` ∪ `covering_fields`, with nested fields
/// mapped to their top-level ancestor and plugin dependencies persisted in
/// `fields` by the builders.
///
/// * `Global` forces root/global ownership.
/// * `Group(g)` requires group `g` to exist, its members to cover the complete
///   dependency set, and the placement to be legal.
/// * `Auto` is the base-pinned inference: a build pinned to a base is owned by
///   the single group whose members cover its complete dependency set
///   (including a root group); a set spanning groups, containing an ungrouped
///   or unresolved dependency, or a root build stays root/global.
fn resolve_index_owner(
    dataset: &Dataset,
    metadata: &IndexMetadata,
    request: IndexOwnerRequest,
    base_id: Option<u32>,
) -> Result<Option<u32>> {
    if is_system_index(metadata) {
        if let IndexOwnerRequest::Group(group_id) = request {
            return Err(Error::invalid_input(format!(
                "system index '{}' cannot be owned by column group {group_id}; system indices \
                 stay root/global",
                metadata.name
            )));
        }
        return Ok(None);
    }
    if !dataset.manifest.has_column_groups() {
        return match request {
            IndexOwnerRequest::Group(group_id) => Err(Error::invalid_input(format!(
                "cannot create an index owned by column group {group_id}: this dataset has no \
                 column groups (legacy layout)"
            ))),
            IndexOwnerRequest::Auto | IndexOwnerRequest::Global => Ok(None),
        };
    }

    let definitions = dataset.manifest.effective_column_groups()?;
    let owners = top_level_owner_map(&dataset.schema().fields);
    let (mapped, unmapped) =
        IndexMetadata::dependency_owners(&owners, &metadata.fields, &metadata.covering_fields);

    match request {
        IndexOwnerRequest::Global => Ok(None),
        IndexOwnerRequest::Group(group_id) => {
            let definition = definitions
                .iter()
                .find(|definition| definition.group_id == group_id)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "column group {group_id} does not exist on this dataset; cannot create \
                         an index owned by it"
                    ))
                })?;
            if let Some(field_id) = unmapped.first() {
                return Err(Error::invalid_input(format!(
                    "index '{}' depends on field {field_id}, which is not a schema field (for \
                     example a reserved hidden column); column group {group_id} cannot own an \
                     index with an unresolved dependency",
                    metadata.name
                )));
            }
            if mapped.is_empty() {
                return Err(Error::invalid_input(format!(
                    "index '{}' declares no field dependencies; column group {group_id} cannot \
                     own an index that covers no field",
                    metadata.name
                )));
            }
            if let Some((field_id, top_level)) = mapped
                .iter()
                .copied()
                .find(|(_, top_level)| !definition.field_ids.contains(top_level))
            {
                return Err(Error::invalid_input(format!(
                    "index '{}' depends on field {field_id} (top-level field {top_level}), which \
                     is not a member of column group {group_id} (members {:?}); an index \
                     explicitly owned by a group may only depend on that group's fields",
                    metadata.name, definition.field_ids
                )));
            }
            if !base_conforms_to_group(definition, base_id) {
                return Err(Error::invalid_input(format!(
                    "index '{}' cannot be owned by column group {group_id} at {}: the group's \
                     data base is {}, and a non-root group's index must stay on a registered \
                     is_dataset_root=false base (its group's base or an explicit fast base)",
                    metadata.name,
                    describe_index_base(base_id),
                    describe_index_base(definition.base_id)
                )));
            }
            Ok(Some(group_id))
        }
        IndexOwnerRequest::Auto => {
            // A root build is root/global by default even when its fields
            // belong to a root group; only a base-pinned build infers a group.
            if base_id.is_none() || mapped.is_empty() || !unmapped.is_empty() {
                return Ok(None);
            }
            let mut top_levels: Vec<i32> = Vec::with_capacity(mapped.len());
            for (_, top_level) in mapped {
                if !top_levels.contains(&top_level) {
                    top_levels.push(top_level);
                }
            }
            let mut matched = definitions.iter().filter(|definition| {
                top_levels
                    .iter()
                    .all(|top_level| definition.field_ids.contains(top_level))
            });
            let Some(definition) = matched.next() else {
                return Ok(None);
            };
            if matched.next().is_some() || !base_conforms_to_group(definition, base_id) {
                return Ok(None);
            }
            Ok(Some(definition.group_id))
        }
    }
}

/// Validate a base that index files are relocated onto: it must be registered
/// in the read version and be a data-only (or dataset-root) base that does not
/// point at another dataset's root. A same-operation `AddBase` is not accepted
/// because relocation updates the committed index metadata in place.
fn ensure_target_index_base(dataset: &Dataset, target_base: u32) -> Result<()> {
    if !dataset.manifest.base_paths.contains_key(&target_base) {
        return Err(Error::invalid_input(format!(
            "index base id {target_base} is not registered on this dataset"
        )));
    }
    dataset.ensure_writable_group_base(target_base)
}

/// The object key of `location` relative to the index directory `dir`.
fn relative_object_path(dir: &Path, location: &Path) -> Option<String> {
    let dir = dir.as_ref().trim_end_matches('/');
    let rest = location.as_ref().strip_prefix(dir)?.trim_start_matches('/');
    (!rest.is_empty()).then(|| rest.to_string())
}

/// Move one committed segment's files to `target_dir`, using the column-group
/// layout's same-UUID/same-content relocation protocol.
///
/// A relocation only changes where the bytes live: the source must carry a
/// digest for every file and a matching `content_digest`, and the target may
/// already exist only as a partial copy of those exact files. Matching files
/// are reused, missing files are copied, and any extra or different object in
/// the target directory fails closed (nothing is overwritten or deleted).
async fn relocate_index_files(
    index: &IndexMetadata,
    source_store: &Storage,
    source_dir: &Path,
    target_store: &Storage,
    target_dir: &Path,
) -> Result<Vec<IndexFile>> {
    index.validate_new_segment_digests().map_err(|error| {
        Error::invalid_input(format!(
            "cannot relocate index '{}' (segment {}): {error}; digest-less legacy/imported \
             segments are read-only and must be rebuilt under a new UUID with digests instead",
            index.name, index.uuid
        ))
    })?;
    let files = index.files.clone().unwrap_or_default();
    let expected: BTreeMap<&str, &IndexFile> = files
        .iter()
        .map(|file| (file.path.as_str(), file))
        .collect();

    // A relocation target may already hold part or all of the same content
    // from an earlier attempt; anything else there means the directory belongs
    // to someone else and must not be touched.
    let mut existing: HashSet<String> = HashSet::new();
    let mut stream = target_store.list(Some(target_dir));
    loop {
        match stream.next().await {
            None => break,
            Some(Ok(meta)) => {
                let relative =
                    relative_object_path(target_dir, &meta.location).ok_or_else(|| {
                        Error::internal(format!(
                            "list of relocation target '{}' returned '{}' outside the directory",
                            target_dir, meta.location
                        ))
                    })?;
                if !expected.contains_key(relative.as_str()) {
                    return Err(Error::invalid_input(format!(
                        "relocation target directory '{}' for index '{}' (segment {}) already \
                         contains unexpected object '{}'; a relocation may only resume a partial \
                         copy of the same files and never deletes or overwrites other objects",
                        target_dir, index.name, index.uuid, relative
                    )));
                }
                existing.insert(relative);
            }
            Some(Err(error)) => match Error::from(error) {
                Error::NotFound { .. } => break,
                other => return Err(other),
            },
        }
    }

    for file in &files {
        let source_path = join_relative_path(source_dir, file.path.as_str());
        let target_path = join_relative_path(target_dir, file.path.as_str());
        let requested_digest = file
            .digest
            .as_deref()
            .expect("validate_new_segment_digests checked every file digest");
        let source_digest = digest_index_file_stream(
            source_store,
            &source_path,
            &file.path,
            file.size_bytes,
        )
        .await
        .map_err(|error| match error {
            Error::InvalidInput { .. } => Error::invalid_input(format!(
                "cannot relocate index '{}' (segment {}): source file '{}' does not match its \
                 recorded size/content digest; refusing to copy corrupt content",
                index.name, index.uuid, file.path
            )),
            other => Error::io(format!(
                "cannot read source index file '{}' for relocation of index '{}' (segment {}): \
                 {other}",
                source_path, index.name, index.uuid
            )),
        })?;
        if source_digest.as_slice() != requested_digest {
            return Err(Error::invalid_input(format!(
                "cannot relocate index '{}' (segment {}): source file '{}' does not match its \
                 recorded size/content digest; refusing to copy corrupt content",
                index.name, index.uuid, file.path
            )));
        }
        if existing.contains(file.path.as_str()) {
            let target_digest = digest_index_file_stream(
                target_store,
                &target_path,
                &file.path,
                file.size_bytes,
            )
            .await
            .map_err(|error| match error {
                Error::InvalidInput { .. } => Error::invalid_input(format!(
                    "relocation target file '{}' for index '{}' (segment {}) already exists \
                         with different content; refusing to overwrite. Inspect and clean the \
                         partial target directory, or rebuild the index under a new UUID",
                    target_path, index.name, index.uuid
                )),
                other => Error::io(format!(
                    "cannot read existing relocation target file '{}' for index '{}' \
                         (segment {}): {other}",
                    target_path, index.name, index.uuid
                )),
            })?;
            if target_digest.as_slice() != requested_digest {
                return Err(Error::invalid_input(format!(
                    "relocation target file '{}' for index '{}' (segment {}) already exists with \
                     different content; refusing to overwrite. Inspect and clean the partial \
                     target directory, or rebuild the index under a new UUID",
                    target_path, index.name, index.uuid
                )));
            }
        } else {
            // Stream the copy through the object-store copy path so a large
            // index segment never has to fit in memory as one byte buffer.
            source_store
                .copy_bulk(&source_path, target_store, &target_path)
                .await
                .map_err(|error| {
                    Error::io(format!(
                        "cannot copy source index file '{}' to '{}' for relocation of index '{}' \
                         (segment {}): {error}",
                        source_path, target_path, index.name, index.uuid
                    ))
                })?;
        }
    }

    // Re-read the target once: the files must now contain exactly the expected
    // bytes, even if a stale worker touched the directory while we copied.
    for file in &files {
        let target_path = join_relative_path(target_dir, file.path.as_str());
        let target_digest = digest_index_file_stream(
            target_store,
            &target_path,
            &file.path,
            file.size_bytes,
        )
        .await
        .map_err(|error| match error {
            Error::InvalidInput { .. } => Error::invalid_input(format!(
                "relocation target file '{}' for index '{}' (segment {}) does not match the \
                     expected content after copy; the target directory may be concurrently \
                     written. Retry the relocation",
                target_path, index.name, index.uuid
            )),
            other => Error::io(format!(
                "relocation target file '{}' for index '{}' (segment {}) is not readable \
                     after the copy: {other}",
                target_path, index.name, index.uuid
            )),
        })?;
        let requested_digest = file
            .digest
            .as_deref()
            .expect("validate_new_segment_digests checked every file digest");
        if target_digest.as_slice() != requested_digest {
            return Err(Error::invalid_input(format!(
                "relocation target file '{}' for index '{}' (segment {}) does not match the \
                 expected content after copy; the target directory may be concurrently written. \
                 Retry the relocation",
                target_path, index.name, index.uuid
            )));
        }
    }
    Ok(files)
}

impl Dataset {
    /// Build an index directly on a registered base.
    ///
    /// All index formats route their writers to the target base. Ownership is
    /// explicit and independent of placement: by default the complete
    /// dependency set decides it — an index whose key, covering and plugin
    /// dependencies all belong to one column group (including a root group) is
    /// owned by that group, while a set spanning groups or containing an
    /// ungrouped or unresolved dependency stays root/global. Use
    /// [`Self::create_group_index`] or [`CreateIndexBuilder::column_group_id`]
    /// to require an owner; a group-owned index may be placed on any registered
    /// `is_dataset_root=false` base, not only its group's data base (an
    /// explicit fast base).
    ///
    /// A `true` (`is_dataset_root=true`) base is rejected.
    pub async fn create_index_on_base(
        &mut self,
        columns: &[&str],
        index_type: IndexType,
        name: Option<String>,
        params: &dyn IndexParams,
        replace: bool,
        target_base: u32,
    ) -> Result<IndexMetadata> {
        ensure_target_index_base(self, target_base)?;
        let index_name = name.clone().unwrap_or_else(|| default_index_name(columns));
        // Route all index writers through the target base. Scalar builds have
        // used this path directly; vector builds use the same LanceIndexStore
        // and no longer need a build-at-root-then-copy fallback.
        let store = self.storage(Some(target_base)).await?;
        let dir = self.index_dir_for_base(Some(target_base))?;
        let previous = self.index_write_target.take();
        self.index_write_target = Some((target_base, store, dir));
        let result = CreateIndexBuilder::new(self, columns, index_type, params)
            .name(index_name)
            .replace(replace)
            .base_id(Some(target_base))
            .execute()
            .await;
        self.index_write_target = previous;
        result
    }

    /// Create an index explicitly owned by one column group.
    ///
    /// `group_id` names the owning group. The complete dependency set of the
    /// built index — key, covering and plugin dependencies, with nested fields
    /// counted through their top-level ancestor — must belong to that group, or
    /// the build is rejected. `base` selects the placement: `None` uses the
    /// group's data base (the dataset root for a root group), while
    /// `Some(base_id)` places the index on that registered
    /// `is_dataset_root=false` base. A non-root group's index may sit on its
    /// data base (co-located) or on another false base (an explicit fast base);
    /// a root group's index may use the root or a false base. A `true`
    /// (`is_dataset_root=true`) base is rejected.
    // Index builders take each option as its own argument; folding the
    // placement options into a struct would change the public API for a lint.
    #[allow(clippy::too_many_arguments)]
    pub async fn create_group_index(
        &mut self,
        group_id: u32,
        columns: &[&str],
        index_type: IndexType,
        name: Option<String>,
        params: &dyn IndexParams,
        replace: bool,
        base: Option<u32>,
    ) -> Result<IndexMetadata> {
        let definition = group_definition_for_index(self, group_id)?;
        let target_base = base.or(definition.base_id);
        if let Some(target_base) = target_base {
            ensure_target_index_base(self, target_base)?;
        }
        let index_name = name.clone().unwrap_or_else(|| default_index_name(columns));
        CreateIndexBuilder::new(self, columns, index_type, params)
            .name(index_name)
            .replace(replace)
            .base_id(target_base)
            .column_group_id(Some(group_id))
            .execute()
            .await
    }

    /// Copy an existing index's files to a registered base and update
    /// `IndexMetadata::base_id`. The old files stay for old versions and GC.
    ///
    /// Ownership is preserved: a root/global index stays root/global and a
    /// group-owned index stays owned by its group. A group-owned index may move
    /// between its group's data base and an explicit fast base, or between two
    /// false bases; ownership never follows field membership. On the
    /// column-group layout the move is a same-UUID, same-`content_digest`
    /// relocation (digest-less legacy/imported segments fail closed). A `true`
    /// (`is_dataset_root=true`) base is never a valid target.
    pub async fn move_index_to_base(&mut self, name: &str, target_base: u32) -> Result<()> {
        let names = [name.to_string()];
        self.move_indices_to_base(&names, target_base).await
    }

    /// Copy an existing index's files to the dataset root and update
    /// `IndexMetadata::base_id`.
    ///
    /// The root counterpart of [`Self::move_index_to_base`]: a root/global
    /// index or a root group's co-located index may return to the root, while a
    /// non-root group's index cannot live there and the move is rejected.
    /// Ownership, UUID and `content_digest` are preserved.
    pub async fn move_index_to_root(&mut self, name: &str) -> Result<()> {
        let names = [name.to_string()];
        self.move_indices_to_target(&names, None).await
    }

    /// Copy the files of one or more logical indices to `target_base` and
    /// replace their metadata in a single commit.
    ///
    /// This is the bulk form of [`Self::move_index_to_base`].
    pub(crate) async fn move_indices_to_base(
        &mut self,
        names: &[String],
        target_base: u32,
    ) -> Result<()> {
        self.move_indices_to_target(names, Some(target_base)).await
    }

    /// Relocate the files of one or more logical indices to `target_base`
    /// (`None` is the dataset root), preserving ownership, UUID and digests.
    async fn move_indices_to_target(
        &mut self,
        names: &[String],
        target_base: Option<u32>,
    ) -> Result<()> {
        if let Some(target_base) = target_base {
            ensure_target_index_base(self, target_base)?;
        }
        let mut indices = Vec::new();
        let mut seen = HashSet::new();
        for name in names {
            let found = self.load_indices_by_name(name).await?;
            if found.is_empty() {
                return Err(Error::invalid_input(format!(
                    "index `{name}` does not exist"
                )));
            }
            for index in found {
                if seen.insert(index.uuid) {
                    indices.push(index);
                }
            }
        }
        if indices.is_empty() {
            return Ok(());
        }
        self.ensure_move_target_allowed(&indices, target_base)?;
        self.relocate_indices_to_target(indices, target_base)
            .await?;
        Ok(())
    }

    /// Check that every segment that would move may legally live on
    /// `target_base`.
    ///
    /// A registered false base accepts any owner: root/global and group-owned
    /// indices alike (the latter as an explicit fast base). The dataset root
    /// accepts root/global and root-group indices; a non-root group's index has
    /// no root placement, so moving it there is rejected. Segments already at
    /// the target are no-ops and skip the check.
    fn ensure_move_target_allowed(
        &self,
        indices: &[IndexMetadata],
        target_base: Option<u32>,
    ) -> Result<()> {
        if target_base.is_some() {
            return Ok(());
        }
        for index in indices.iter().filter(|index| index.base_id.is_some()) {
            let Some(group_id) = index.column_group_id else {
                continue;
            };
            let Some(definition) = self.manifest.group_by_id(group_id)? else {
                return Err(Error::invalid_input(format!(
                    "index '{}' (segment {}) is owned by column group {group_id}, which has no \
                     column-group definition; cannot move it to the dataset root",
                    index.name, index.uuid
                )));
            };
            if definition.base_id.is_some() {
                return Err(Error::invalid_input(format!(
                    "cannot move index '{}' (segment {}) to the dataset root: it is owned by \
                     non-root column group {group_id}, whose data base is {}; a non-root group's \
                     index must stay on a registered is_dataset_root=false base (its group's \
                     base or an explicit fast base)",
                    index.name,
                    index.uuid,
                    describe_index_base(definition.base_id)
                )));
            }
        }
        Ok(())
    }

    /// Q4's second commit: relocate every index segment whose explicit owner is
    /// `group_id` and whose files still live on `source_base` onto
    /// `target_base`, as one legacy `CreateIndex` replacement commit.
    ///
    /// Only explicit ownership selects segments. Root/global indices
    /// (`column_group_id == None`) are never moved, and a group-owned index on
    /// an explicit fast base (`base_id != source_base`) is left where it is.
    /// Segments already on the target base are a no-op, so retrying a move
    /// after the data commit (or after both commits) converges instead of
    /// allocating a new version. UUID, owner, file list and `content_digest`
    /// are preserved; only `base_id` and the files' location change, which is
    /// the column-group layout's same-UUID/same-digest relocation rule.
    pub(crate) async fn relocate_colocated_group_indices(
        &mut self,
        group_id: u32,
        source_base: Option<u32>,
        target_base: u32,
    ) -> Result<()> {
        ensure_target_index_base(self, target_base)?;
        if source_base == Some(target_base) {
            return Ok(());
        }
        let indices = load_all_indices(self).await?;
        let selected: Vec<IndexMetadata> = indices
            .iter()
            .filter(|index| {
                index.column_group_id == Some(group_id)
                    && index.base_id == source_base
                    && index.base_id != Some(target_base)
            })
            .cloned()
            .collect();
        if selected.is_empty() {
            return Ok(());
        }
        self.relocate_indices_to_target(selected, Some(target_base))
            .await?;
        Ok(())
    }

    /// Relocate committed index segments onto `target_base` (`None` is the
    /// dataset root) in one legacy `CreateIndex` replacement commit.
    ///
    /// On the column-group layout this uses the same-UUID/same-digest
    /// relocation protocol (digest-less legacy/imported segments fail closed);
    /// the legacy layout keeps its plain file copy. Returns whether any segment
    /// moved: a list already on the target base commits nothing.
    async fn relocate_indices_to_target(
        &mut self,
        indices: Vec<IndexMetadata>,
        target_base: Option<u32>,
    ) -> Result<bool> {
        if let Some(target_base) = target_base {
            ensure_target_index_base(self, target_base)?;
        }
        if indices.is_empty() {
            return Ok(false);
        }
        let column_group_layout = self.manifest.has_column_groups();
        let target_root = self.index_dir_for_base(target_base)?;
        let target_store = self.storage(target_base).await?;
        let mut updated = Vec::with_capacity(indices.len());
        let mut changed = false;
        for index in &indices {
            if index.base_id == target_base {
                updated.push(index.clone());
                continue;
            }
            let source_root = self.indice_files_dir(index)?;
            let source_store = self.storage(index.base_id).await?;
            let source_dir = source_root.join(index.uuid.to_string());
            let target_dir = target_root.clone().join(index.uuid.to_string());
            let files = if column_group_layout {
                relocate_index_files(
                    index,
                    source_store.as_ref(),
                    &source_dir,
                    target_store.as_ref(),
                    &target_dir,
                )
                .await?
            } else {
                let files = if let Some(files) = &index.files {
                    files.clone()
                } else {
                    list_index_files_with_sizes(source_store.as_ref(), &source_dir).await?
                };
                for file in &files {
                    let source_path = join_relative_path(&source_dir, file.path.as_str());
                    let target_path = join_relative_path(&target_dir, file.path.as_str());
                    source_store
                        .copy_bulk(&source_path, target_store.as_ref(), &target_path)
                        .await?;
                }
                files
            };
            let mut moved = index.clone();
            moved.base_id = target_base;
            moved.files = Some(files);
            updated.push(moved);
            changed = true;
        }
        if !changed {
            return Ok(false);
        }
        let transaction = TransactionBuilder::new(
            self.manifest.version,
            Operation::CreateIndex {
                new_indices: updated,
                removed_indices: indices,
            },
        )
        .build();
        self.apply_commit(transaction, &Default::default(), &Default::default())
            .await?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    mod fm_b;
    mod staged_publication;
    mod staged_tagged;
    mod standalone_segment;
    mod wp6_owner;

    use super::*;
    use crate::dataset::{
        ColumnAlteration, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode,
        NewColumnTransform, WriteMode, WriteParams,
    };
    use crate::index::{DatasetIndexExt, IndexScanStatisticsOptions, IndexSegment};
    use crate::utils::test::captured_warnings::CapturedWarnings;
    use crate::utils::test::covering;
    use crate::utils::test::{
        DatagenExt, FailingProxyStore, FragmentCount, FragmentRowCount, copy_test_data_to_tmp,
    };
    use arrow::datatypes::{Float32Type, Int32Type, Int64Type};
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::cast::AsArray;
    use arrow_array::{
        Array, FixedSizeListArray, ListArray, RecordBatchIterator, RecordBatchReader,
    };
    use arrow_array::{Int32Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use datafusion::common::ScalarValue;
    use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
    use lance_core::utils::{address::RowAddress, tempfile::TempStrDir};
    use lance_datagen::{self, ArrayGeneratorExt, gen_batch};
    use lance_index::optimize::OptimizeOptions;
    use lance_index::progress::IndexBuildProgress;
    use lance_index::scalar::{
        AnyQuery, BloomFilterQuery, FullTextSearchQuery, LabelListQuery, SargableQuery,
        SearchResult, TextQuery, TokenQuery, bitmap::BITMAP_LOOKUP_NAME,
        inverted::tokenizer::InvertedIndexParams, json::JsonQuery,
    };
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::kmeans::{KMeansParams, train_kmeans};
    use lance_io::storage::BackendWrapper;
    use lance_linalg::distance::{DistanceType, MetricType};
    use lance_table::format::BasePath;
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use std::{
        collections::{BTreeSet, HashSet},
        ops::Bound,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use tracing_subscriber::layer::SubscriberExt;
    use uuid::Uuid;

    /// Names of the immediate children of `_indices`, i.e. one entry per
    /// stored index directory.
    async fn index_dir_names(dataset: &Dataset) -> HashSet<String> {
        dataset
            .table_state
            .storage
            .read_dir(dataset.indices_dir())
            .await
            .unwrap()
            .into_iter()
            .collect()
    }

    #[derive(Debug)]
    struct FailAfterStage {
        stage: &'static str,
        skip: usize,
        completed: AtomicUsize,
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for FailAfterStage {
        async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
            Ok(())
        }

        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }

        async fn stage_complete(&self, stage: &str) -> Result<()> {
            if stage == self.stage && self.completed.fetch_add(1, Ordering::SeqCst) == self.skip {
                return Err(Error::io("injected failure after index write"));
            }
            Ok(())
        }
    }

    #[rstest]
    #[case::btree(IndexType::BTree, "write_btree_index")]
    #[case::bitmap(IndexType::Bitmap, "write_bitmap_index")]
    #[case::inverted(IndexType::Inverted, "write_metadata")]
    #[case::fm(IndexType::Fm, "build_fmindex_partitions")]
    #[case::minhash(IndexType::MinHashLsh, "compute_signatures")]
    #[tokio::test]
    async fn test_failed_index_build_cleanup(
        #[case] index_type: IndexType,
        #[case] stage: &'static str,
        #[values(false, true)] uncommitted: bool,
        #[values(false, true)] local: bool,
    ) {
        let tmp = TempStrDir::default();
        let uri = if local { tmp.as_str() } else { "memory://" };
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("text", Utf8, [Some("alpha"), None, Some("beta"), Some("")])
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let params = ScalarIndexParams::for_builtin(index_type.try_into().unwrap());
        let original = dataset
            .create_index_builder(&["text"], index_type, &params)
            .name("text_idx".into())
            .await
            .unwrap();
        let directories = index_dir_names(&dataset).await;
        let version = dataset.version().version;
        let progress = Arc::new(FailAfterStage {
            stage,
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let mut builder = dataset
            .create_index_builder(&["text"], index_type, &params)
            .name("text_idx".into())
            .replace(true)
            .progress(progress.clone());
        let error = if uncommitted {
            builder.execute_uncommitted().await.unwrap_err()
        } else {
            builder.await.unwrap_err()
        };
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert_eq!(progress.completed.load(Ordering::SeqCst), 1);
        assert_eq!(dataset.version().version, version);
        assert_eq!(index_dir_names(&dataset).await, directories);
        assert_eq!(
            dataset.load_indices_by_name("text_idx").await.unwrap()[0].uuid,
            original.uuid
        );
        let result = dataset
            .scan()
            .filter("text = 'alpha'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[0]);
    }

    #[rstest]
    #[case::empty(false, 0)]
    #[case::first_segment(true, 0)]
    #[case::second_segment(true, 1)]
    #[tokio::test]
    async fn test_failed_multi_segment_index_build_cleanup(
        #[case] train: bool,
        #[case] skip: usize,
    ) {
        let batches = RecordBatchIterator::new(
            [Ok(create_text_batch(0, 2)), Ok(create_text_batch(2, 4))],
            create_text_batch(0, 1).schema(),
        );
        let mut dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::new("fm".into())
            .with_params(&serde_json::json!({"num_segments": 2}));
        let progress = Arc::new(FailAfterStage {
            stage: "build_fmindex_partitions",
            skip,
            completed: AtomicUsize::new(0),
        });
        let error = dataset
            .create_index_builder(&["text"], IndexType::Fm, &params)
            .train(train)
            .progress(progress.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert_eq!(progress.completed.load(Ordering::SeqCst), skip + 1);
        assert!(index_dir_names(&dataset).await.is_empty());
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_failed_index_build_keeps_caller_directory_and_allows_retry() {
        let mut dataset = Dataset::write(
            gen_batch()
                .col("id", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(4.into(), 1.into()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let uuid = Uuid::new_v4();
        let directory = dataset.indices_dir().join(uuid.to_string());
        let sentinel = directory.clone().join("other-worker");
        dataset
            .table_state
            .storage
            .put(&sentinel, b"keep")
            .await
            .unwrap();
        let params = ScalarIndexParams::default();
        let progress = Arc::new(FailAfterStage {
            stage: "write_btree_index",
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let mut builder = dataset
            .create_index_builder(&["id"], IndexType::BTree, &params)
            .index_uuid(uuid)
            .name("retry_idx".into())
            .progress(progress);
        let error = builder.execute_uncommitted().await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        let staged = builder.execute_uncommitted().await.unwrap();
        assert_eq!(staged.uuid, uuid);
        assert_eq!(staged.name, "retry_idx");
        assert!(dataset.table_state.storage.exists(&sentinel).await.unwrap());
        for file in staged.files.as_ref().unwrap() {
            assert!(
                dataset
                    .table_state
                    .storage
                    .exists(&directory.clone().join(file.path.as_str()))
                    .await
                    .unwrap()
            );
        }
        dataset
            .commit_existing_index_segments("retry_idx", "id", vec![staged])
            .await
            .unwrap();
        let result = dataset
            .scan()
            .filter("id = 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[2]);
    }

    #[rstest]
    #[case::partial_write(false)]
    #[case::delete_error(true)]
    #[tokio::test]
    async fn test_failed_index_build_storage_cleanup(#[case] delete_error: bool) {
        let dataset = Dataset::write(
            gen_batch()
                .col("id", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(4.into(), 1.into()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let faults = Arc::new(FailingProxyStore::new());
        if delete_error {
            faults.fail_when("delete", "_indices/", "injected delete failure");
        } else {
            faults.fail_after_n("put", "_indices/", 1, "injected index write failure");
        }
        let mut dataset = dataset.with_backend_wrappers(vec![faults as Arc<dyn BackendWrapper>]);
        let params = ScalarIndexParams::default();
        let mut builder = dataset.create_index_builder(&["id"], IndexType::BTree, &params);
        if delete_error {
            builder = builder.progress(Arc::new(FailAfterStage {
                stage: "write_btree_index",
                skip: 0,
                completed: AtomicUsize::new(0),
            }));
        }
        let error = builder.await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        let expected = if delete_error {
            "injected failure after index write"
        } else {
            "injected index write failure"
        };
        assert!(error.to_string().contains(expected), "{error}");
        assert!(
            !error.to_string().contains("injected delete failure"),
            "{error}"
        );
        assert_eq!(index_dir_names(&dataset).await.is_empty(), !delete_error);
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }

    #[rstest]
    #[case::whole_table(false)]
    #[case::fragment(true)]
    #[tokio::test]
    async fn test_failed_vector_index_build_cleanup_and_retry(#[case] fragment: bool) {
        let mut dataset = Dataset::write(
            gen_batch()
                .col("id", lance_datagen::array::step::<Int32Type>())
                .col(
                    "vector",
                    lance_datagen::array::rand_vec::<Float32Type>(4.into()),
                )
                .into_reader_rows(8.into(), 1.into()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(vec![0.0; 4]),
            4,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap(),
        );
        let progress = Arc::new(FailAfterStage {
            stage: "merge_partitions",
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let mut builder = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("vector_idx".into())
            .progress(progress.clone());
        if fragment {
            builder = builder.fragments(vec![0]);
        }
        let error = builder.execute_uncommitted().await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert_eq!(progress.completed.load(Ordering::SeqCst), 1);
        drop(builder);
        assert!(index_dir_names(&dataset).await.is_empty());
        dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("vector_idx".into())
            .await
            .unwrap();
        let all = dataset.scan().try_into_batch().await.unwrap();
        let query = all["vector"].as_fixed_size_list().value(0);
        let query = query.as_primitive::<Float32Type>();
        let expected = dataset
            .scan()
            .nearest("vector", query, 3)
            .unwrap()
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        let actual = dataset
            .scan()
            .nearest("vector", query, 3)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let expected_ids = expected["id"].as_primitive::<Int32Type>().values();
        let actual_ids = actual["id"].as_primitive::<Int32Type>().values();
        let recall = actual_ids
            .iter()
            .filter(|id| expected_ids.contains(id))
            .count() as f64
            / expected_ids.len() as f64;
        assert_eq!(recall, 1.0, "IVF_FLAT with one partition should be exact");
    }

    #[test]
    fn test_inverted_training_params_include_build_only_fields() {
        let params = InvertedIndexParams::default()
            .memory_limit_mb(4096)
            .num_workers(7);
        let scalar_params = ScalarIndexParams::new("inverted".to_string())
            .with_params(&params.to_training_json().unwrap());
        let json: serde_json::Value =
            serde_json::from_str(scalar_params.params.as_ref().unwrap()).unwrap();
        assert_eq!(
            json.get("memory_limit"),
            Some(&serde_json::Value::from(4096))
        );
        assert_eq!(json.get("num_workers"), Some(&serde_json::Value::from(7)));
    }

    #[rstest]
    #[case::omitted(r#"{"base_tokenizer":"ngram"}"#, false)]
    #[case::explicit(
        r#"{"base_tokenizer":"ngram","stem":true,"remove_stop_words":true}"#,
        true
    )]
    fn test_generic_inverted_params_preserve_ngram_defaults(
        #[case] raw_params: &str,
        #[case] expected_word_filters: bool,
    ) {
        let provided: serde_json::Value = serde_json::from_str(raw_params).unwrap();
        let params = ScalarIndexParams::new("inverted".to_string()).with_params(&provided);
        let resolved = serde_json::to_value(resolved_inverted_params(&params).unwrap()).unwrap();
        assert_eq!(resolved["base_tokenizer"], "ngram");
        assert_eq!(resolved["stem"], expected_word_filters);
        assert_eq!(resolved["remove_stop_words"], expected_word_filters);
    }

    /// The Java binding passes the params string through unchanged, so a typo
    /// there must fail the build instead of training with default parameters.
    #[tokio::test]
    async fn test_malformed_scalar_params_json_is_rejected() {
        let mut dataset = gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(10))
            .await
            .unwrap();

        let params = ScalarIndexParams {
            index_type: "bloomfilter".to_string(),
            // Truncated JSON: parses as no valid JSON value.
            params: Some(r#"{"fpp": 0.00"#.to_string()),
        };
        let err = dataset
            .create_index(&["i"], IndexType::BloomFilter, None, &params, false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("EOF while parsing"), "{err}");
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }

    #[test]
    fn test_default_index_name() {
        // Single field - preserved as-is
        assert_eq!(default_index_name(&["user-id"]), "user-id");
        assert_eq!(default_index_name(&["user:id"]), "user:id");
        assert_eq!(default_index_name(&["userId"]), "userId");

        // Nested paths - joined with dot
        assert_eq!(
            default_index_name(&["meta-data", "user-id"]),
            "meta-data.user-id"
        );
        assert_eq!(
            default_index_name(&["MetaData", "userId"]),
            "MetaData.userId"
        );

        // Path with dots in field names - escape
        assert_eq!(
            default_index_name(&["meta.data", "user.id"]),
            "`meta.data`.`user.id`"
        );

        // Empty input
        assert_eq!(default_index_name(&[]), "");
    }

    #[tokio::test]
    async fn test_default_index_name_with_special_chars() {
        // Verify default index names preserve special characters in column names.
        let mut dataset = gen_batch()
            .col("user-id", lance_datagen::array::step::<Int32Type>())
            .col("user:id", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);

        // Create index on column with hyphen
        let idx1 = CreateIndexBuilder::new(&mut dataset, &["user-id"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap();
        assert_eq!(idx1.name, "user-id_idx");

        // Create index on column with colon
        let idx2 = CreateIndexBuilder::new(&mut dataset, &["user:id"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap();
        assert_eq!(idx2.name, "user:id_idx");

        // Verify both indices exist
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 2);
    }

    #[rstest]
    #[tokio::test]
    async fn test_index_on_nested_field_not_an_identifier(
        #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
        #[values(
            &["s", "1st"],
            &["s", "null"],
            &["s", "TRUE"],
            &["1h", "val"],
            &["null", "val"],
            &["True", "val"],
            &["interval", "val"],
            &["payload", "user", "id"]
        )]
        names: &[&str],
    ) {
        // Paths such as `s.1st`, `null.val` and `payload.user.id` do not parse
        // as field paths in SQL: the training scan must quote every name.
        let values = Arc::new(Int32Array::from_iter_values(0..100)) as arrow_array::ArrayRef;
        let column = names[1..].iter().rev().fold(values, |child, name| {
            let field = ArrowField::new(*name, child.data_type().clone(), true);
            Arc::new(arrow_array::StructArray::from(vec![(
                Arc::new(field),
                child,
            )]))
        });
        let batch = RecordBatch::try_from_iter([(names[0], column)]).unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();

        let path = format!("`{}`", names.join("`.`"));
        let params = ScalarIndexParams::default();
        dataset
            .create_index(&[path.as_str()], index_type, None, &params, false)
            .await
            .unwrap();

        for (filter, expected) in [("= 7", 1), ("IS NULL", 0)] {
            let mut scan = dataset.scan();
            scan.filter(&format!("{path} {filter}")).unwrap();
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), expected, "{path} {filter}");
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_index_next_to_column_named_like_its_quoted_path(
        #[values(IndexType::BTree, IndexType::Bitmap)] index_type: IndexType,
        #[values(("a", "`a`"), ("`a`", "a"))] (indexed, other): (&str, &str),
    ) {
        // `a` in backticks can mean the column `a`, or be the whole name of
        // another column. The index must hold the values of the right one.
        let batch = RecordBatch::try_from_iter([
            (
                indexed,
                Arc::new(Int32Array::from(vec![3, 1, 4, 2])) as arrow_array::ArrayRef,
            ),
            (other, Arc::new(Int32Array::from(vec![101, 104, 102, 103]))),
        ])
        .unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let path = format_field_path(&[indexed]);
        let params = ScalarIndexParams::default();
        dataset
            .create_index(&[path.as_str()], index_type, None, &params, false)
            .await
            .unwrap();

        let mut scan = dataset.scan();
        scan.filter(&format!("{path} = 2")).unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);

        dataset.delete(&format!("{path} >= 100")).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 4);
    }

    #[rstest]
    #[case("tags", "`tags`")]
    #[case("`tags`", "tags")]
    #[case("tag`s", "tags")]
    #[tokio::test]
    async fn test_fts_index_on_list_next_to_similar_name(
        #[case] indexed: &str,
        #[case] other: &str,
    ) {
        let list = |word: &str| {
            let mut builder = ListBuilder::new(StringBuilder::new());
            builder.append_value([Some(word), Some("both")]);
            Arc::new(builder.finish()) as arrow_array::ArrayRef
        };
        let batch =
            RecordBatch::try_from_iter([(other, list("wrong")), (indexed, list("right"))]).unwrap();
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let path = format_field_path(&[indexed]);
        let params = InvertedIndexParams::default();
        dataset
            .create_index(&[path.as_str()], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();

        for (word, expected) in [("right", 1), ("wrong", 0)] {
            let query = FullTextSearchQuery::new(word.to_string())
                .with_column(path.clone())
                .unwrap();
            let mut scan = dataset.scan();
            scan.full_text_search(query).unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), expected, "{path} {word}");
        }
    }

    #[tokio::test]
    async fn test_index_name_collision_with_explicit_name() {
        // Test collision handling when explicit name conflicts with default name.
        let mut dataset = gen_batch()
            .col("a", lance_datagen::array::step::<Int32Type>())
            .col("b", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);

        // (a) Explicit name on first index, default on second that would collide
        // Create index on "a" with explicit name "b_idx"
        let idx1 = CreateIndexBuilder::new(&mut dataset, &["a"], IndexType::BTree, &params)
            .name("b_idx".to_string())
            .execute()
            .await
            .unwrap();
        assert_eq!(idx1.name, "b_idx");

        // Create index on "b" with default name - would be "b_idx" but that's taken
        // so it should get "b_idx_2"
        let idx2 = CreateIndexBuilder::new(&mut dataset, &["b"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap();
        assert_eq!(idx2.name, "b_idx_2");

        // Verify both indices exist
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 2);
    }

    #[tokio::test]
    async fn test_index_name_collision_explicit_errors() {
        // Test that explicit name collision with existing index errors.
        let mut dataset = gen_batch()
            .col("a", lance_datagen::array::step::<Int32Type>())
            .col("b", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);

        // (b) Default name on first, explicit same name on second should error
        // Create index on "a" with default name "a_idx"
        let idx1 = CreateIndexBuilder::new(&mut dataset, &["a"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap();
        assert_eq!(idx1.name, "a_idx");

        // Try to create index on "b" with explicit name "a_idx" - should error
        let result = CreateIndexBuilder::new(&mut dataset, &["b"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .execute()
            .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("already exists"));
    }

    /// A covered index still names the same column by its keyed prefix. Both
    /// the auto-naming loop and the explicit-name check must recognize an
    /// existing covered index as matching its keyed field, not the full
    /// `fields` vector including the carried column -- which would otherwise
    /// silently rename around it (auto) or spuriously reject as "different
    /// fields" (explicit) instead of reaching the ordinary "already exists,
    /// use replace=True" outcome.
    #[tokio::test]
    async fn test_index_name_collision_recognizes_covered_index() {
        let mut dataset = gen_batch()
            .col("a", lance_datagen::array::step::<Int32Type>())
            .col("b", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(100))
            .await
            .unwrap();

        covering::commit_synthetic_covered_index(&mut dataset, "a_idx", "a", "b").await;

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);

        // Default naming (the auto-name loop): must recognize the covered
        // "a_idx" as the same field, not silently rename around it to
        // "a_idx_2".
        let err = CreateIndexBuilder::new(&mut dataset, &["a"], IndexType::BTree, &params)
            .execute()
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("already exists, please specify a different name or use replace=True"),
            "{err}"
        );

        // Explicit naming (the existing_named_indices check): must not
        // misfire "different fields" for the same reason.
        let err2 = CreateIndexBuilder::new(&mut dataset, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .execute()
            .await
            .unwrap_err();
        assert!(
            err2.to_string()
                .contains("already exists, please specify a different name or use replace=True"),
            "{err2}"
        );
    }

    /// An "fts" build on a column that already has an inverted index must find
    /// that index instead of committing a second one as "<column>_idx_2".
    #[rstest]
    #[case::fts_after_fts("fts", "fts")]
    #[case::fts_after_inverted("inverted", "fts")]
    #[tokio::test]
    async fn test_fts_alias_repeated_build_collides_with_existing_inverted_index(
        #[case] first: &str,
        #[case] second: &str,
    ) {
        let batches = RecordBatchIterator::new(
            vec![Ok(create_text_batch(0, 10))],
            create_text_batch(0, 1).schema(),
        );
        let mut dataset = Dataset::write(batches, "memory://", None).await.unwrap();

        let params = ScalarIndexParams::new(first.to_string());
        CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Scalar, &params)
            .execute()
            .await
            .unwrap();

        let params = ScalarIndexParams::new(second.to_string());
        let err = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Scalar, &params)
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Index { .. }), "{err}");
        assert!(
            err.to_string()
                .contains("already exists, please specify a different name or use replace=True"),
            "{err}"
        );
        assert_eq!(dataset.load_indices().await.unwrap().len(), 1);

        CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Scalar, &params)
            .replace(true)
            .execute()
            .await
            .unwrap();
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "text_idx");
    }

    /// The same guard shape, duplicated in `execute_multi_segment_fmindex`
    /// (the multi-segment FM-Index build path) under its own default-naming
    /// loop and its own explicit-name check. `train(false)` keeps this test
    /// fast: the guard runs before any real FM training, so an untrained
    /// empty segment is enough to reach it.
    #[tokio::test]
    async fn test_fmindex_multi_segment_name_collision_recognizes_covered_index() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let batch1 = create_text_batch(0, 10);
        let batch2 = create_text_batch(10, 20);
        let write_params = WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 5,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new(
            vec![Ok(batch1), Ok(batch2)],
            create_text_batch(0, 1).schema(),
        );
        let mut dataset = Dataset::write(batches, &dataset_uri, Some(write_params))
            .await
            .unwrap();

        covering::commit_synthetic_covered_index(&mut dataset, "text_idx", "text", "id").await;

        let params = ScalarIndexParams {
            index_type: "fm".to_string(),
            params: Some(r#"{"num_segments": 2}"#.to_string()),
        };

        // Default naming: must recognize the covered "text_idx" as the same
        // field, not silently rename around it to "text_idx_2".
        let err = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .train(false)
            .execute()
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("already exists, please specify a different name or use replace=True"),
            "{err}"
        );

        // Explicit naming: must not misfire "different fields" for the same
        // reason.
        let err2 = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
            .name("text_idx".to_string())
            .train(false)
            .execute()
            .await
            .unwrap_err();
        assert!(
            err2.to_string()
                .contains("already exists, please specify a different name or use replace=True"),
            "{err2}"
        );
    }

    /// `IndexConfig("fm", {"num_segments": N})` reaches the builder as
    /// `IndexType::Scalar` with the plugin name in the params, and must be
    /// split into segments the same way as an `IndexType::Fm` request. Other
    /// plugins have no `num_segments` and still build a single index.
    #[rstest]
    #[case::fm(IndexType::Fm, "fm", 2)]
    #[case::scalar(IndexType::Scalar, "fm", 2)]
    #[case::scalar_uppercase(IndexType::Scalar, "FM", 2)]
    #[case::scalar_btree(IndexType::Scalar, "btree", 1)]
    #[tokio::test]
    async fn test_fmindex_num_segments_for_index_type(
        #[case] index_type: IndexType,
        #[case] plugin_name: &str,
        #[case] expected_segments: usize,
    ) {
        let batches = RecordBatchIterator::new(
            vec![Ok(create_text_batch(0, 10)), Ok(create_text_batch(10, 20))],
            create_text_batch(0, 1).schema(),
        );
        let write_params = WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        };
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let params = ScalarIndexParams {
            index_type: plugin_name.to_string(),
            params: Some(r#"{"num_segments": 2}"#.to_string()),
        };
        CreateIndexBuilder::new(&mut dataset, &["text"], index_type, &params)
            .name("text_idx".to_string())
            .execute()
            .await
            .unwrap();

        let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(segments.len(), expected_segments);
    }

    /// The multi-segment FM-Index build picks its default name like the
    /// single-segment path: it steps past a name held by another kind of index
    /// on the same column, so `replace` cannot drop that index, and keeps one
    /// held by an FM index, so a rebuild with `replace` takes its place.
    #[rstest]
    #[case::fm(IndexType::Fm)]
    #[case::scalar(IndexType::Scalar)]
    #[tokio::test]
    async fn test_fmindex_multi_segment_default_name_matches_index_type(
        #[case] index_type: IndexType,
    ) {
        let batches = RecordBatchIterator::new(
            vec![Ok(create_text_batch(0, 10)), Ok(create_text_batch(10, 20))],
            create_text_batch(0, 1).schema(),
        );
        let write_params = WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        };
        let mut dataset = Dataset::write(batches, "memory://", Some(write_params))
            .await
            .unwrap();
        let btree_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::BTree, &btree_params)
            .train(false)
            .execute()
            .await
            .unwrap();

        let params = ScalarIndexParams {
            index_type: "fm".to_string(),
            params: Some(r#"{"num_segments": 2}"#.to_string()),
        };
        for _ in 0..2 {
            CreateIndexBuilder::new(&mut dataset, &["text"], index_type, &params)
                .replace(true)
                .execute()
                .await
                .unwrap();
        }

        // The BTree keeps `text_idx`; the rebuild replaces the two FM segments
        // under `text_idx_2` instead of adding `text_idx_3`.
        let btree = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(btree.len(), 1);
        let btree_details = btree[0].index_details.as_ref().unwrap();
        assert!(btree_details.type_url.ends_with("BTreeIndexDetails"));
        let fm_segments = dataset.load_indices_by_name("text_idx_2").await.unwrap();
        assert_eq!(fm_segments.len(), 2);
        let extra = dataset.load_indices_by_name("text_idx_3").await.unwrap();
        assert!(extra.is_empty());
    }

    #[tokio::test]
    async fn test_concurrent_create_index_same_name_returns_retryable_conflict() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let reader = gen_batch()
            .col("a", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(100),
                lance_datagen::BatchCount::from(1),
            );
        let dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let read_version = dataset.manifest.version;
        let mut reader1 = dataset.checkout_version(read_version).await.unwrap();
        let mut reader2 = dataset.checkout_version(read_version).await.unwrap();

        let first = CreateIndexBuilder::new(&mut reader1, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .execute()
            .await;
        assert!(
            first.is_ok(),
            "first create_index should succeed: {first:?}"
        );
        let dirs_before = index_dir_names(&reader1).await;
        assert_eq!(dirs_before.len(), 1);

        let second = CreateIndexBuilder::new(&mut reader2, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .execute()
            .await;
        assert!(
            matches!(second, Err(Error::RetryableCommitConflict { .. })),
            "second concurrent create_index should be retryable, got {second:?}"
        );
        assert_eq!(
            index_dir_names(&reader1).await,
            dirs_before,
            "the index directory of the rejected CreateIndex must be reclaimed"
        );

        let latest_indices = reader1.load_indices_by_name("a_idx").await.unwrap();
        assert_eq!(latest_indices.len(), 1);
    }

    /// A multi-segment FM-Index build that loses to a concurrent CreateIndex of
    /// the same name must reclaim the segment directories it minted, and the
    /// winner's directories must survive.
    #[tokio::test]
    async fn test_concurrent_multi_segment_fmindex_reclaims_segment_dirs() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let batches = RecordBatchIterator::new(
            vec![Ok(create_text_batch(0, 10)), Ok(create_text_batch(10, 20))],
            create_text_batch(0, 1).schema(),
        );
        let write_params = WriteParams {
            max_rows_per_file: 10,
            ..Default::default()
        };
        let dataset = Dataset::write(batches, &dataset_uri, Some(write_params))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let read_version = dataset.manifest.version;
        let mut winner = dataset.checkout_version(read_version).await.unwrap();
        let mut loser = dataset.checkout_version(read_version).await.unwrap();
        let params = ScalarIndexParams {
            index_type: "fm".to_string(),
            params: Some(r#"{"num_segments": 2}"#.to_string()),
        };
        CreateIndexBuilder::new(&mut winner, &["text"], IndexType::Fm, &params)
            .name("text_idx".to_string())
            .execute()
            .await
            .unwrap();
        let dirs_before = index_dir_names(&winner).await;
        assert_eq!(dirs_before.len(), 2);

        let error = CreateIndexBuilder::new(&mut loser, &["text"], IndexType::Fm, &params)
            .name("text_idx".to_string())
            .execute()
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains(
                "CreateIndex transaction was preempted by concurrent transaction CreateIndex"
            ),
            "{error}"
        );
        assert_eq!(
            index_dir_names(&winner).await,
            dirs_before,
            "the segment directories of the rejected multi-segment build must be reclaimed"
        );
        let committed = winner.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(committed.len(), 2);
    }

    #[rstest]
    #[case::drop_indexed("drop", "value", true, false)]
    #[case::drop_unrelated("drop", "other", false, false)]
    #[case::cast_indexed("cast", "value", true, false)]
    #[case::cast_unrelated("cast", "other", false, false)]
    #[case::rename_indexed("rename", "value", false, false)]
    #[case::drop_caller_named_uuid("drop", "value", true, true)]
    #[tokio::test]
    async fn test_create_index_after_concurrent_schema_change(
        #[case] change: &str,
        #[case] column: &str,
        #[case] expect_conflict: bool,
        #[case] caller_index_uuid: bool,
        #[values(IndexType::Bitmap, IndexType::ZoneMap)] index_type: IndexType,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [1, 2, 3]),
            ("value", Int32, [Some(10), None, Some(20)]),
            ("other", Int32, [Some(100), None, Some(200)])
        )
        .unwrap();
        let reader =
            RecordBatchIterator::new([Ok(batch.clone()), Ok(batch.clone())], batch.schema());
        let mut writer = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(writer.get_fragments().len(), 2);
        let mut concurrent = writer.clone();
        if change == "drop" {
            concurrent.drop_columns(&[column]).await.unwrap();
        } else {
            let alteration = ColumnAlteration::new(column.to_string());
            let alteration = match change {
                "cast" => alteration.cast_to(DataType::Int64),
                "rename" => alteration.rename("renamed".to_string()),
                _ => panic!("unknown schema change: {change}"),
            };
            concurrent.alter_columns(&[alteration]).await.unwrap();
        }
        let schema_version = concurrent.manifest.version;
        let expected = concurrent
            .scan()
            .filter("id = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let params =
            ScalarIndexParams::for_builtin(BuiltinIndexType::try_from(index_type).unwrap());
        let caller_uuid = caller_index_uuid.then(Uuid::new_v4);
        let dirs_before = index_dir_names(&writer).await;
        let mut builder = CreateIndexBuilder::new(&mut writer, &["value"], index_type, &params)
            .name("value_idx".to_string());
        if let Some(uuid) = caller_uuid {
            builder = builder.index_uuid(uuid);
        }
        let result = builder.execute().await;
        if expect_conflict {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error}"
            );
            let operation = if change == "drop" { "Project" } else { "Merge" };
            assert!(
                error.to_string().contains(&format!(
                    "CreateIndex transaction was preempted by concurrent transaction {operation}"
                )),
                "{error}"
            );
            if let Some(uuid) = caller_uuid {
                let mut expected_dirs = dirs_before.clone();
                expected_dirs.insert(uuid.to_string());
                assert_eq!(
                    index_dir_names(&writer).await,
                    expected_dirs,
                    "the caller-named index directory must be kept after the preempted \
                     CreateIndex"
                );
            } else {
                assert_eq!(
                    index_dir_names(&writer).await,
                    dirs_before,
                    "the index directory of the preempted CreateIndex must be reclaimed"
                );
            }
        } else {
            result.unwrap();
        }

        concurrent.checkout_latest().await.unwrap();
        assert_eq!(
            concurrent.manifest.version,
            schema_version + u64::from(!expect_conflict)
        );
        let indices = concurrent.load_indices_by_name("value_idx").await.unwrap();
        assert_eq!(indices.len(), usize::from(!expect_conflict));
        let actual = concurrent
            .scan()
            .filter("id = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.num_rows(), 2);
        if !expect_conflict {
            let indexed_column = if change == "rename" {
                "renamed"
            } else {
                "value"
            };
            let filter = format!("{indexed_column} = 10 OR {indexed_column} IS NULL");
            let mut indexed_scan = concurrent.scan();
            indexed_scan.filter(&filter).unwrap();
            let plan = indexed_scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
            let indexed = indexed_scan.try_into_batch().await.unwrap();
            let mut scanner = concurrent.scan();
            scanner.use_scalar_index(false);
            scanner.filter(&filter).unwrap();
            assert_eq!(indexed, scanner.try_into_batch().await.unwrap());
            assert_eq!(indexed.num_rows(), 4);
        }
    }

    // Casting the item of an indexed list gives only the item a new field id:
    // the list keeps its id and its logical type, and still must conflict.
    #[rstest]
    #[case::cast_indexed("value", "value", true)]
    #[case::cast_unrelated("value", "other", false)]
    #[case::cast_item_of_indexed_list("labels", "labels.item", true)]
    #[case::cast_next_to_indexed_list("labels", "other", false)]
    #[tokio::test]
    async fn test_alter_columns_cast_after_concurrent_create_index(
        #[case] indexed: &str,
        #[case] column: &str,
        #[case] expect_conflict: bool,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [1, 2, 3]),
            ("value", Int32, [Some(10), None, Some(20)]),
            ("other", Int32, [Some(100), None, Some(200)])
        )
        .unwrap();
        let labels = ListArray::from_iter_primitive::<Int32Type, _, _>([
            Some(vec![Some(1), Some(2)]),
            None,
            Some(vec![Some(2), None]),
        ]);
        let labels_field = ArrowField::new("labels", labels.data_type().clone(), true);
        let batch = batch
            .try_with_column(labels_field, Arc::new(labels))
            .unwrap();
        let reader =
            RecordBatchIterator::new([Ok(batch.clone()), Ok(batch.clone())], batch.schema());
        let mut handle1 = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(handle1.get_fragments().len(), 2);
        let mut handle2 = handle1.clone();

        let (index_type, builtin, filter) = match indexed {
            "value" => (IndexType::BTree, BuiltinIndexType::BTree, "value = 10"),
            "labels" => (
                IndexType::LabelList,
                BuiltinIndexType::LabelList,
                "array_has_any(labels, [1])",
            ),
            other => panic!("no index is defined for column {other}"),
        };
        let params = ScalarIndexParams::for_builtin(builtin);
        let index_name = format!("{indexed}_idx");
        handle1
            .create_index(
                &[indexed],
                index_type,
                Some(index_name.clone()),
                &params,
                false,
            )
            .await
            .unwrap();
        let index_version = handle1.manifest.version;

        let alteration = ColumnAlteration::new(column.to_string()).cast_to(DataType::Int64);
        let result = handle2.alter_columns(&[alteration]).await;
        if expect_conflict {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error}"
            );
            let message = error.to_string();
            let expected = "Merge transaction was preempted by concurrent transaction CreateIndex";
            assert!(message.contains(expected), "{message}");
        } else {
            result.unwrap();
        }

        handle1.checkout_latest().await.unwrap();
        assert_eq!(
            handle1.manifest.version,
            index_version + u64::from(!expect_conflict)
        );
        let expected_type = if expect_conflict {
            DataType::Int32
        } else {
            DataType::Int64
        };
        assert_eq!(
            handle1.schema().field(column).unwrap().data_type(),
            expected_type
        );
        let indices = handle1.load_indices_by_name(&index_name).await.unwrap();
        assert_eq!(indices.len(), 1);

        let mut indexed_scan = handle1.scan();
        indexed_scan.filter(filter).unwrap();
        let plan = indexed_scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let indexed = indexed_scan.try_into_batch().await.unwrap();
        let mut scanner = handle1.scan();
        scanner.use_scalar_index(false);
        scanner.filter(filter).unwrap();
        assert_eq!(indexed, scanner.try_into_batch().await.unwrap());
        assert_eq!(indexed.num_rows(), 2);
    }

    #[tokio::test]
    async fn test_concurrent_replace_index_same_name_returns_retryable_conflict() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let reader = gen_batch()
            .col("a", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(100),
                lance_datagen::BatchCount::from(1),
            );
        let mut dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let original = CreateIndexBuilder::new(&mut dataset, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .execute()
            .await
            .unwrap();

        let read_version = dataset.manifest.version;
        let mut reader1 = dataset.checkout_version(read_version).await.unwrap();
        let mut reader2 = dataset.checkout_version(read_version).await.unwrap();

        let replacement = CreateIndexBuilder::new(&mut reader1, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .replace(true)
            .execute()
            .await
            .unwrap();
        assert_ne!(replacement.uuid, original.uuid);

        let second = CreateIndexBuilder::new(&mut reader2, &["a"], IndexType::BTree, &params)
            .name("a_idx".to_string())
            .replace(true)
            .execute()
            .await;
        assert!(
            matches!(second, Err(Error::RetryableCommitConflict { .. })),
            "second concurrent replace should be retryable, got {second:?}"
        );

        let latest_indices = reader1.load_indices_by_name("a_idx").await.unwrap();
        assert_eq!(latest_indices.len(), 1);
        assert_eq!(latest_indices[0].uuid, replacement.uuid);
        assert_ne!(latest_indices[0].uuid, original.uuid);
    }

    // Helper function to create test data with text field suitable for inverted index
    fn create_text_batch(start: i32, end: i32) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let texts = (start..end)
            .map(|i| match i % 3 {
                0 => format!("document {} with some text content", i),
                1 => format!("another document {} containing different words", i),
                _ => format!("text sample {} for testing inverted index", i),
            })
            .collect::<Vec<_>>();

        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(start..end)),
                Arc::new(StringArray::from_iter_values(texts)),
            ],
        )
        .unwrap()
    }

    async fn prepare_vector_ivf(dataset: &Dataset, vector_column: &str) -> IvfBuildParams {
        let batch = dataset
            .scan()
            .project(&[vector_column.to_string()])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let vectors = batch
            .column_by_name(vector_column)
            .expect("vector column should exist")
            .as_fixed_size_list();
        let dim = vectors.value_length() as usize;
        let values = vectors.values().as_primitive::<Float32Type>();

        let kmeans = train_kmeans::<Float32Type>(
            values,
            KMeansParams::new(None, 10, 1, DistanceType::L2),
            dim,
            4,
            3,
        )
        .unwrap();
        let centroids = Arc::new(
            FixedSizeListArray::try_new_from_values(
                kmeans.centroids.as_primitive::<Float32Type>().clone(),
                dim as i32,
            )
            .unwrap(),
        );
        IvfBuildParams::try_with_centroids(4, centroids).unwrap()
    }

    async fn write_vector_fragment_dataset(uri: &str) -> Dataset {
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(256),
                lance_datagen::BatchCount::from(4),
            );
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn test_get_frags_from_ordered_ids_accepts_unsorted_duplicates() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);
        let first = fragments[0].id() as u32;
        let second = fragments[1].id() as u32;

        let resolved = dataset.get_frags_from_ordered_ids(&[second, first, second, u32::MAX]);

        assert_eq!(resolved.len(), 4);
        assert_eq!(resolved[0].as_ref().unwrap().id() as u32, second);
        assert_eq!(resolved[1].as_ref().unwrap().id() as u32, first);
        assert_eq!(resolved[2].as_ref().unwrap().id() as u32, second);
        assert!(resolved[3].is_none());
    }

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

    #[tokio::test]
    async fn test_execute_uncommitted() {
        // Test the complete workflow that covers the user's specified code pattern:
        // 1. Create dataset with multiple fragments
        // 2. Get fragment IDs from dataset using dataset.get_fragments()
        // 3. Create CreateIndexBuilder with fragments() method
        // 4. Call execute_uncommitted() to get IndexMetadata
        // 5. Verify IndexMetadata contains correct fragment_bitmap

        // Create temporary directory for dataset
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        // Create test data with multiple fragments
        let batch1 = create_text_batch(0, 10);
        let batch2 = create_text_batch(10, 20);
        let batch3 = create_text_batch(20, 30);

        let write_params = WriteParams {
            max_rows_per_file: 10, // Force multiple fragments
            max_rows_per_group: 5,
            ..Default::default()
        };

        // Write dataset with multiple batches to create multiple fragments
        let batches = RecordBatchIterator::new(
            vec![Ok(batch1), Ok(batch2), Ok(batch3)],
            create_text_batch(0, 1).schema(),
        );
        let mut dataset = Dataset::write(batches, &dataset_uri, Some(write_params))
            .await
            .unwrap();

        let params = InvertedIndexParams::default();

        // Get fragment IDs from the dataset
        let fragments = dataset.get_fragments();
        let fragment_ids: Vec<u32> = fragments.iter().map(|f| f.id() as u32).collect();
        assert!(
            fragment_ids.len() >= 2,
            "Should have multiple fragments for testing"
        );

        // Test fragments() method with specific fragment IDs and ensure duplicate/out-of-order fragments are handled properly
        let selected_fragments = vec![
            fragment_ids[1],
            fragment_ids[0],
            fragment_ids[1],
            fragment_ids[2],
        ];
        let selected_fragments_expected = vec![fragment_ids[0], fragment_ids[1], fragment_ids[2]];

        let mut builder =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
                .name("fragment_index".to_string())
                .fragments(selected_fragments.clone());

        // Execute uncommitted to get index metadata
        let index_metadata = builder.execute_uncommitted().await.unwrap();

        // Verify the IndexMetadata contains the correct fragment_bitmap
        let fragment_bitmap = index_metadata.fragment_bitmap.unwrap();
        let indexed_fragments: Vec<u32> = fragment_bitmap.iter().collect();
        assert_eq!(
            indexed_fragments, selected_fragments_expected,
            "Index should only cover the selected fragments"
        );

        // Verify other metadata fields
        assert_eq!(index_metadata.name, "fragment_index");
        assert!(!index_metadata.uuid.is_nil());
        assert!(index_metadata.created_at.is_some());
    }

    #[tokio::test]
    async fn test_fts_empty_fragment_build_rejects_uuid_collision() {
        let batch = arrow_array::record_batch!(("text", Utf8, ["searchable"])).unwrap();
        let batches = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(batches, "memory://", None).await.unwrap();
        let params = InvertedIndexParams::default();
        let live = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("live".into())
            .await
            .unwrap();
        let root_metadata = dataset
            .indices_dir()
            .join(live.uuid.to_string())
            .join(lance_index::scalar::inverted::METADATA_FILE);
        let store = &dataset.table_state.storage;
        let before = store.read_one_all(&root_metadata).await.unwrap();

        let scalar_params = ScalarIndexParams::new("fts".into());
        let error = dataset
            .create_index_builder(&["text"], IndexType::Scalar, &scalar_params)
            .name("replacement".into())
            .fragments(vec![])
            .index_uuid(live.uuid)
            .execute_uncommitted()
            .await
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("index_uuid is no longer accepted for Inverted"),
            "{error}"
        );
        let after = dataset
            .table_state
            .storage
            .read_one_all(&root_metadata)
            .await
            .unwrap();
        assert_eq!(before, after);
    }

    /// Records every stage event with the reads and writes the dataset's
    /// object store has done by then.
    #[derive(Debug)]
    struct IoRecordingProgress {
        store: Arc<lance_io::storage::Storage>,
        events: std::sync::Mutex<Vec<(String, String, u64, u64)>>,
    }

    impl IoRecordingProgress {
        fn record(&self, kind: &str, stage: &str) {
            let io = self.store.io_stats_snapshot();
            self.events.lock().unwrap().push((
                kind.to_string(),
                stage.to_string(),
                io.read_iops,
                io.write_iops,
            ));
        }
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for IoRecordingProgress {
        async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
            self.record("start", stage);
            Ok(())
        }

        async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
            Ok(())
        }

        async fn stage_complete(&self, stage: &str) -> Result<()> {
            self.record("complete", stage);
            Ok(())
        }
    }

    /// The I/O a stage does on the dataset's object store.
    #[derive(Debug, Clone, Copy)]
    enum StageIo {
        Read,
        Write,
        ReadWrite,
        Nothing,
        /// Not checked.
        Any,
    }

    /// Builds the index and checks that it reports `expected` stages, in
    /// order and one at a time, and the I/O each of them does.
    async fn assert_build_stages(
        mut dataset: Dataset,
        column: &str,
        index_type: IndexType,
        params: &ScalarIndexParams,
        fragments: Option<Vec<u32>>,
        train: bool,
        expected: &[(&str, StageIo)],
    ) {
        let progress = Arc::new(IoRecordingProgress {
            store: dataset.table_state.storage.clone(),
            events: Default::default(),
        });
        let mut builder = CreateIndexBuilder::new(&mut dataset, &[column], index_type, params)
            .train(train)
            .progress(progress.clone());
        if let Some(fragments) = fragments {
            builder = builder.fragments(fragments);
        }
        builder.execute_uncommitted().await.unwrap();

        let events = progress.events.lock().unwrap().clone();
        let tags = events
            .iter()
            .map(|(kind, stage, _, _)| format!("{kind}:{stage}"))
            .collect::<Vec<_>>();
        let expected_tags = expected
            .iter()
            .flat_map(|(stage, _)| [format!("start:{stage}"), format!("complete:{stage}")])
            .collect::<Vec<_>>();
        assert_eq!(tags, expected_tags);
        for ((stage, io), events) in expected.iter().zip(events.chunks(2)) {
            let reads = events[1].2 - events[0].2;
            let writes = events[1].3 - events[0].3;
            let matches = match io {
                StageIo::Read => reads > 0 && writes == 0,
                StageIo::Write => reads == 0 && writes > 0,
                StageIo::ReadWrite => reads > 0 && writes > 0,
                StageIo::Nothing => reads == 0 && writes == 0,
                StageIo::Any => true,
            };
            assert!(
                matches,
                "{stage} did {reads} reads and {writes} writes, expected {io:?}"
            );
        }
    }

    /// Two fragments with a column for each scalar index type built below.
    async fn stage_test_dataset() -> Dataset {
        let json = std::collections::HashMap::from([(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        )]);
        gen_batch()
            .col("id", lance_datagen::array::step::<Int64Type>())
            .col(
                "labels",
                lance_datagen::array::rand_list(&DataType::Int64, false),
            )
            .col("text", lance_datagen::array::random_sentence(2, 6, false))
            .col(
                "doc",
                lance_datagen::array::cycle_utf8_literals(&[
                    r#"{"x":1}"#,
                    r#"{"x":2}"#,
                    r#"{"x":3}"#,
                ])
                .with_metadata(json),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(20))
            .await
            .unwrap()
    }

    fn json_btree_params() -> ScalarIndexParams {
        ScalarIndexParams {
            index_type: "json".to_string(),
            params: Some(r#"{"target_index_type":"btree","path":"x"}"#.to_string()),
        }
    }

    #[rstest]
    #[case::btree(
        "id",
        IndexType::BTree,
        ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("sort_values", StageIo::Read),
            ("write_btree_index", StageIo::Write),
        ]
    )]
    #[case::bitmap_segment(
        "id",
        IndexType::Bitmap,
        ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
        Some(vec![0]),
        true,
        &[
            ("load_data", StageIo::Any),
            ("sort_values", StageIo::Read),
            ("write_bitmap_index", StageIo::Write),
        ]
    )]
    #[case::label_list(
        "labels",
        IndexType::LabelList,
        ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("sort_values", StageIo::Read),
            ("write_label_list_index", StageIo::Write),
        ]
    )]
    #[case::zonemap(
        "id",
        IndexType::ZoneMap,
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("train_zones", StageIo::Read),
            ("write_zonemap_index", StageIo::Write),
        ]
    )]
    #[case::zonemap_untrained(
        "id",
        IndexType::ZoneMap,
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        None,
        false,
        &[
            ("load_data", StageIo::Any),
            ("train_zones", StageIo::Nothing),
            ("write_zonemap_index", StageIo::Write),
        ]
    )]
    #[case::bloomfilter(
        "id",
        IndexType::BloomFilter,
        ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("train_zones", StageIo::Read),
            ("write_bloomfilter_index", StageIo::Write),
        ]
    )]
    #[case::ngram(
        "text",
        IndexType::NGram,
        ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("tokenize_docs", StageIo::Read),
            ("write_ngram_index", StageIo::Write),
        ]
    )]
    #[case::fmindex(
        "text",
        IndexType::Fm,
        ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("build_fmindex_partitions", StageIo::ReadWrite),
        ]
    )]
    #[case::minhash_lsh(
        "text",
        IndexType::MinHashLsh,
        ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("compute_signatures", StageIo::ReadWrite),
            ("write_bands", StageIo::Write),
        ]
    )]
    // Type inference may already have read every fragment, so the target's
    // sort reads what is left, if anything.
    #[case::json_btree(
        "doc",
        IndexType::Scalar,
        json_btree_params(),
        None,
        true,
        &[
            ("load_data", StageIo::Any),
            ("infer_json_type", StageIo::Read),
            ("sort_values", StageIo::Any),
            ("write_btree_index", StageIo::Write),
        ]
    )]
    #[tokio::test]
    async fn test_scalar_index_build_reports_its_stages(
        #[case] column: &str,
        #[case] index_type: IndexType,
        #[case] params: ScalarIndexParams,
        #[case] fragments: Option<Vec<u32>>,
        #[case] train: bool,
        #[case] expected: &[(&str, StageIo)],
    ) {
        let dataset = stage_test_dataset().await;
        assert_build_stages(
            dataset, column, index_type, &params, fragments, train, expected,
        )
        .await;
    }

    #[cfg(feature = "geo")]
    #[tokio::test]
    async fn test_rtree_build_reports_its_stages() {
        let (schema, batches) = crate::utils::test::geo::batches(20, 2);
        let dataset = Dataset::write(
            RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 20,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // The bounding boxes are sorted from a local spill file, which is
        // not the dataset's object store.
        assert_build_stages(
            dataset,
            "geometry",
            IndexType::RTree,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::RTree),
            None,
            true,
            &[
                ("load_data", StageIo::Any),
                ("compute_bboxes", StageIo::Read),
                ("sort_bboxes", StageIo::Nothing),
                ("write_rtree_index", StageIo::Write),
            ],
        )
        .await;
    }

    #[rstest]
    #[case::btree(IndexType::BTree)]
    #[case::fts(IndexType::Inverted)]
    #[case::bitmap(IndexType::Bitmap)]
    #[case::ivf_pq(IndexType::IvfPq)]
    #[tokio::test]
    async fn test_merge_index_metadata_soft_break(#[case] index_type: IndexType) {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(8),
                lance_datagen::BatchCount::from(1),
            );
        let dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        #[allow(deprecated)]
        let err = dataset
            .merge_index_metadata(
                &Uuid::new_v4(),
                index_type,
                None,
                Arc::new(NoopIndexBuildProgress),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("no longer supports merge_index_metadata"),
            "expected merge_index_metadata soft-break error, got: {err}"
        );
    }

    /// Assert a committed segment directory holds exactly one canonical BTree
    /// payload — one `page_data.lance` + one `page_lookup.lance` — and no `part_*`
    /// shard files. Locks the "every segment has exactly one lookup" invariant.
    async fn assert_canonical_btree_segment(dataset: &Dataset, uuid: &Uuid) {
        let index_dir = dataset.indices_dir().join(uuid.to_string());
        let files = list_index_files_with_sizes(&dataset.table_state.storage, &index_dir)
            .await
            .unwrap();
        let names: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            names.iter().filter(|n| **n == "page_lookup.lance").count(),
            1,
            "segment must have exactly one canonical page_lookup.lance, got {names:?}"
        );
        assert_eq!(
            names.iter().filter(|n| **n == "page_data.lance").count(),
            1,
            "segment must have exactly one canonical page_data.lance, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n.starts_with("part_")),
            "segment must have no part_* shard files, got {names:?}"
        );
    }

    #[tokio::test]
    async fn test_segmented_btree_multi_fragment_commit_and_search() {
        let test_dir = TempStrDir::default();
        let dataset = gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(4),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 4);

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let mut segments = Vec::new();
        for fragment in &fragments {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
                    .name("value_btree_segments".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        let segment_uuids = segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();

        dataset
            .commit_existing_index_segments("value_btree_segments", "value", segments)
            .await
            .unwrap();

        let committed = dataset
            .load_indices_by_name("value_btree_segments")
            .await
            .unwrap();
        assert_eq!(committed.len(), fragments.len());
        for segment_uuid in &segment_uuids {
            assert_canonical_btree_segment(&dataset, segment_uuid).await;
        }

        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "value",
            "value_btree_segments",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        let point_query = SargableQuery::Equals(ScalarValue::Int32(Some(33)));
        let point_matches = match logical
            .search(&point_query, &NoOpMetricsCollector)
            .await
            .unwrap()
        {
            SearchResult::Exact(row_addrs) => row_addrs.true_rows().row_addrs().unwrap().count(),
            other => panic!("expected exact point result, got {other:?}"),
        };
        assert_eq!(point_matches, 1);

        let range_query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(14))),
            Bound::Excluded(ScalarValue::Int32(Some(35))),
        );
        let range_row_addrs = match logical
            .search(&range_query, &NoOpMetricsCollector)
            .await
            .unwrap()
        {
            SearchResult::Exact(row_addrs) => row_addrs,
            other => panic!("expected exact range result, got {other:?}"),
        };
        let searched_fragments = range_row_addrs
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
            .collect::<Vec<_>>();
        assert_eq!(searched_fragments.len(), 21);
        assert_eq!(
            searched_fragments.into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([0, 1, 2])
        );
    }

    #[tokio::test]
    async fn test_btree_distributed_index_uuid_rejected() {
        let test_dir = TempStrDir::default();
        let dataset = gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(16),
            )
            .await
            .unwrap();
        let mut dataset = dataset;
        let fragment_id = dataset.get_fragments()[0].id() as u32;

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        for index_type in [IndexType::BTree, IndexType::Scalar] {
            let err = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
                .name("value_btree_segments".to_string())
                .fragments(vec![fragment_id])
                .index_uuid(Uuid::new_v4())
                .execute_uncommitted()
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected invalid input error, got: {err}"
            );
            assert!(
                err.to_string().contains(
                    "index_uuid is no longer accepted for BTree distributed index builds"
                ),
                "unexpected error: {err}"
            );
        }
    }

    #[tokio::test]
    async fn test_label_list_empty_fragment_build_rejects_uuid_collision() {
        use lance_datagen::{Dimension, array};
        use lance_index::scalar::label_list::BITMAP_LOOKUP_NAME;

        let test_dir = TempStrDir::default();
        let labels = |label| {
            array::cycle_vec_var(
                array::cycle::<Int64Type>(vec![label]),
                Dimension::from(1),
                Dimension::from(2),
            )
        };
        let mut dataset = gen_batch()
            .col("labels_a", labels(1))
            .col("labels_b", labels(3))
            .into_dataset(
                test_dir.as_str(),
                FragmentCount::from(2),
                FragmentRowCount::from(4),
            )
            .await
            .unwrap();
        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
        let live_index = dataset
            .create_index(
                &["labels_a"],
                IndexType::LabelList,
                Some("labels_a_idx".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        let artifact_path = dataset
            .indices_dir()
            .join(live_index.uuid.to_string())
            .join(BITMAP_LOOKUP_NAME);
        let artifact_before = dataset
            .table_state
            .storage
            .read_one_all(&artifact_path)
            .await
            .unwrap();
        let version_before = dataset.version().version;

        for index_type in [IndexType::LabelList, IndexType::Scalar] {
            let err = dataset
                .create_index_builder(&["labels_b"], index_type, &params)
                .name("labels_b_idx".to_string())
                .fragments(vec![])
                .index_uuid(live_index.uuid)
                .execute_uncommitted()
                .await
                .unwrap_err();

            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "expected invalid input error, got: {err}"
            );
            assert!(
                err.to_string().contains(
                    "index_uuid is no longer accepted for LabelList distributed index builds"
                ),
                "unexpected error: {err}"
            );
        }
        assert_eq!(dataset.version().version, version_before);
        let artifact_after = dataset
            .table_state
            .storage
            .read_one_all(&artifact_path)
            .await
            .unwrap();
        assert_eq!(artifact_after, artifact_before);

        let dataset = Dataset::open(test_dir.as_str()).await.unwrap();
        assert_eq!(
            dataset
                .count_rows(Some("array_has_any(labels_a, [1])".to_string()))
                .await
                .unwrap(),
            8
        );
        assert_eq!(
            dataset
                .count_rows(Some("array_has_any(labels_a, [3])".to_string()))
                .await
                .unwrap(),
            0
        );
        let plan = dataset
            .scan()
            .filter("array_has_any(labels_a, [1])")
            .unwrap()
            .explain_plan(false)
            .await
            .unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
            "expected LabelList scalar index query in plan: {plan}"
        );
    }

    #[tokio::test]
    async fn test_label_list_replacement_preserves_index_on_training_error() {
        let dir = TempStrDir::default();
        let labels = ListArray::from_iter_primitive::<Int64Type, _, _>([
            Some(vec![Some(1_i64), Some(2)]),
            Some(vec![Some(2)]),
        ]);
        let batch = RecordBatch::try_from_iter([("labels", Arc::new(labels) as _)]).unwrap();
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(reader, dir.as_str(), None).await.unwrap();
        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
        let name = "labels_idx".to_string();
        let index = dataset
            .create_index(
                &["labels"],
                IndexType::LabelList,
                Some(name.clone()),
                &params,
                false,
            )
            .await
            .unwrap();
        let version = dataset.version().version;

        let training_batch = RecordBatch::try_from_iter([
            ("value", batch["labels"].clone()),
            (
                lance_core::ROW_ADDR,
                Arc::new(arrow_array::UInt64Array::from(vec![0, 1])),
            ),
        ])
        .unwrap();
        let schema = training_batch.schema();
        let failing_reader = RecordBatchIterator::new(
            [
                Ok(training_batch),
                Err(arrow_schema::ArrowError::ComputeError(
                    "training source failed late".into(),
                )),
            ],
            schema,
        );
        let error = dataset
            .create_index_builder(&["labels"], IndexType::LabelList, &params)
            .name(name)
            .replace(true)
            .preprocessed_data(Box::new(failing_reader))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("training source failed late"),
            "{error}"
        );

        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(reopened.version().version, version);
        let indices = reopened.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, index.uuid);
        let predicate = "array_has_any(labels, [1])";
        let mut scan = reopened.scan();
        scan.filter(predicate).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("LabelList"),
            "{plan}"
        );
        assert_eq!(
            reopened.count_rows(Some(predicate.into())).await.unwrap(),
            1
        );
    }

    /// B-tree training rows handed to an index that trains from another shape
    /// are refused, not trained.
    #[tokio::test]
    async fn test_preprocessed_data_for_another_index_type_is_refused() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])
                .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap);
        let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::ZoneMap, &params)
            .preprocessed_data(Box::new(RecordBatchIterator::new(vec![], schema)))
            .execute_uncommitted()
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("preprocessed data for index type 'zonemap'"),
            "{error}"
        );
    }

    /// Value-sorted rows still train a Boolean bitmap index, which itself
    /// accepts unordered input.
    #[tokio::test]
    async fn test_preprocessed_sorted_data_trains_boolean_bitmap() {
        use crate::dataset::scanner::ColumnOrdering;
        use futures::TryStreamExt;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "flag",
            DataType::Boolean,
            true,
        )]));
        let flags = arrow_array::BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
            Some(false),
            None,
            Some(true),
        ]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(flags)]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

        let sorted_batches: Vec<RecordBatch> = {
            let mut scan = dataset.scan();
            scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                "flag".to_string(),
            )]))
            .unwrap();
            scan.with_row_address();
            scan.project_with_transform(&[("value", "flag")]).unwrap();
            scan.try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap()
        };
        let train_schema = sorted_batches[0].schema();
        let sorted_reader =
            RecordBatchIterator::new(sorted_batches.into_iter().map(Ok), train_schema);

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Bitmap);
        let segment = CreateIndexBuilder::new(&mut dataset, &["flag"], IndexType::Bitmap, &params)
            .name("flag_bitmap".to_string())
            .preprocessed_data(Box::new(sorted_reader))
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("flag_bitmap", "flag", vec![segment])
            .await
            .unwrap();

        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "flag",
            "flag_bitmap",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        for (query, expected) in [
            (
                SargableQuery::Equals(ScalarValue::Boolean(Some(true))),
                vec![0, 3, 6],
            ),
            (
                SargableQuery::Equals(ScalarValue::Boolean(Some(false))),
                vec![2, 4],
            ),
            (SargableQuery::IsNull(), vec![1, 5]),
        ] {
            let mut matched: Vec<u64> =
                match logical.search(&query, &NoOpMetricsCollector).await.unwrap() {
                    SearchResult::Exact(rows) => rows
                        .true_rows()
                        .row_addrs()
                        .unwrap()
                        .map(u64::from)
                        .collect(),
                    other => panic!("expected exact result, got {other:?}"),
                };
            matched.sort_unstable();
            assert_eq!(matched, expected, "{query:?}");
        }
    }

    #[tokio::test]
    async fn test_legacy_range_btree_search() {
        let dir = copy_test_data_to_tmp("v7.1.0/btree_range.lance").unwrap();
        let dataset = Dataset::open(&dir.path_str()).await.unwrap();
        let index = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "id",
            "id_idx",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();

        // Key 2 ends the first file's short page and starts the second file.
        let query = SargableQuery::Equals(ScalarValue::Int32(Some(2)));
        let SearchResult::Exact(matches) =
            index.search(&query, &NoOpMetricsCollector).await.unwrap()
        else {
            panic!("expected an exact BTree result");
        };
        let rows = matches.true_rows().row_addrs().unwrap().collect::<Vec<_>>();
        assert_eq!(
            rows,
            [
                RowAddress::new_from_parts(0, 2),
                RowAddress::new_from_parts(1, 0)
            ]
        );
    }

    #[tokio::test]
    async fn test_presorted_btree_index_create() {
        use crate::dataset::scanner::ColumnOrdering;
        use futures::TryStreamExt;

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        // Write the dataset with deliberately unsorted ids so the sort step is real.
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let ids: Vec<i32> = (0..256).rev().collect();
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids))]).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        // The worker scans the dataset's `(id, _rowaddr)` rows and sorts them by value,
        // producing the BTree training stream `(value, _rowaddr)` externally — the "scan,
        // sort, then hand a pre-sorted reader to the builder" path; no `range_id`.
        let sorted_batches: Vec<RecordBatch> = {
            let mut scan = dataset.scan();
            scan.order_by(Some(vec![ColumnOrdering::asc_nulls_first(
                "id".to_string(),
            )]))
            .unwrap();
            scan.with_row_address();
            scan.project_with_transform(&[("value", "id")]).unwrap();
            scan.try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap()
        };
        let train_schema = sorted_batches[0].schema();
        let sorted_reader =
            RecordBatchIterator::new(sorted_batches.into_iter().map(Ok), train_schema);

        // Build one self-contained segment directly from the sorted reader.
        // This is also what the Java binding's generic preprocessed-data path
        // exercises for a BTree index (see `execute_create_index` in
        // `java/lance-jni/src/blocking_dataset.rs`), so this doubles as that
        // path's regression coverage.
        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let segment = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name("id_btree".to_string())
            .preprocessed_data(Box::new(sorted_reader))
            .execute_uncommitted()
            .await
            .unwrap();
        let segment_uuid = segment.uuid;

        // Commit the segment via the segmented-index API — no merge step.
        dataset
            .commit_existing_index_segments("id_btree", "id", vec![segment])
            .await
            .unwrap();

        let committed = dataset.load_indices_by_name("id_btree").await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].uuid, segment_uuid);

        // Exactly one canonical data + one lookup, no shards.
        assert_canonical_btree_segment(&dataset, &segment_uuid).await;

        // The committed index answers a range query correctly.
        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "id",
            "id_btree",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let query = SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(0))),
            Bound::Excluded(ScalarValue::Int32(Some(64))),
        );
        let matched = match logical.search(&query, &NoOpMetricsCollector).await.unwrap() {
            SearchResult::Exact(row_addrs) => row_addrs.true_rows().row_addrs().unwrap().count(),
            other => panic!("expected exact result, got {other:?}"),
        };
        assert_eq!(matched, 64);
    }

    #[tokio::test]
    async fn test_json_bitmap_builds_and_commits_fragment_segments() {
        let json_metadata = HashMap::from([(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        )]);
        let mut dataset = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "doc",
                lance_datagen::array::cycle_utf8_literals(&[r#"{"x":3}"#, r#"{"x":null}"#])
                    .with_metadata(json_metadata),
            )
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(2))
            .await
            .unwrap();
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": "bitmap",
            "path": "x"
        }));
        let mut segments = Vec::new();
        for fragments in [vec![0], vec![1, 2]] {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["doc"], IndexType::Scalar, &params)
                    .name("bitmap_segment".into())
                    .fragments(fragments.clone())
                    .execute_uncommitted()
                    .await
                    .unwrap();
            assert_eq!(segment.fragment_bitmap, Some(fragments.iter().collect()));
            let files = segment.files.as_ref().unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].path, BITMAP_LOOKUP_NAME);

            // The scanner restricts hits to the advertised coverage, so look up the
            // postings directly to catch rows from fragments we did not select.
            let index = crate::index::scalar::open_scalar_index(
                &dataset,
                "doc",
                &segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            for (offset, predicate) in [
                (0, SargableQuery::Equals(ScalarValue::Int64(Some(3)))),
                (1, SargableQuery::IsNull()),
            ] {
                let query = JsonQuery::new(Arc::new(predicate), "x".into());
                let result = index.search(&query, &NoOpMetricsCollector).await.unwrap();
                let SearchResult::Exact(mask) = result else {
                    panic!("expected exact result, got {result:?}");
                };
                let actual = mask.true_rows().row_addrs().unwrap().collect::<Vec<_>>();
                let expected = fragments
                    .iter()
                    .map(|&fragment| RowAddress::new_from_parts(fragment, offset))
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
            }
            segments.push(segment);
        }

        dataset
            .commit_existing_index_segments("bitmap_segment", "doc", segments)
            .await
            .unwrap();
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .filter("json_get_int(doc, 'x') = 3")
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let results = scan.try_into_batch().await.unwrap();
        let mut ids = results["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, [0, 2, 4]);
    }

    #[rstest]
    #[case::bitmap(IndexType::Bitmap)]
    #[case::btree(IndexType::BTree)]
    #[case::ngram(IndexType::NGram)]
    #[case::rtree(IndexType::RTree)]
    fn test_json_empty_fragment_build_rejects_caller_uuid(#[case] target: IndexType) {
        let params = ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
            "target_index_type": target.to_string(),
            "path": "x"
        }));
        let uuid = Uuid::new_v4();
        let err = ensure_index_uuid_allowed(IndexType::Scalar, &params, Some(&[]), Some(&uuid))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        let expected = format!("index_uuid is no longer accepted for {target}");
        assert!(err.to_string().contains(&expected), "{err}");
    }

    /// The bitmap build rejects input that is not ascending by value, and it
    /// judges that with `OrderableScalarValue`, whereas the training stream is
    /// ordered by the scan's own sort. If the two disagreed anywhere, a valid
    /// column would be rejected and index creation would fail for users.
    ///
    /// Floats are where they could plausibly diverge: `OrderableScalarValue`
    /// uses `f64::total_cmp`, which separates `-0.0` from `0.0` and sorts `NaN`
    /// above every finite value, while IEEE comparison calls `-0.0 == 0.0` and
    /// leaves `NaN` unordered. The values are spread over two fragments and are
    /// unsorted within each, so the order the build sees comes from the real
    /// scan rather than from the order the rows were written in.
    #[tokio::test]
    async fn test_bitmap_build_accepts_scan_sorted_floats() {
        use arrow_array::Float64Array;

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "value",
            DataType::Float64,
            true,
        )]));
        let fragments = [
            vec![Some(f64::NAN), Some(0.0), Some(-1.0), None],
            vec![
                Some(-0.0),
                Some(1.0),
                Some(f64::NEG_INFINITY),
                Some(f64::INFINITY),
            ],
        ];
        let batches = fragments
            .iter()
            .map(|values| {
                Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Float64Array::from(values.clone()))],
                )
                .unwrap())
            })
            .collect::<Vec<std::result::Result<_, arrow_schema::ArrowError>>>();
        let reader = RecordBatchIterator::new(batches, schema.clone());

        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Bitmap);
        dataset
            .create_index(
                &["value"],
                IndexType::Bitmap,
                Some("value_idx".to_string()),
                &params,
                false,
            )
            .await
            .expect("scan-sorted float input must be accepted by the bitmap build");

        // The index serves these predicates, so the postings also have to have
        // landed under the right keys.
        for (predicate, expected) in [
            ("value = 1.0", 1),
            ("value = -1.0", 1),
            ("value IS NULL", 1),
            ("value IS NOT NULL", 7),
        ] {
            let count = dataset
                .scan()
                .filter(predicate)
                .unwrap()
                .count_rows()
                .await
                .unwrap();
            assert_eq!(count, expected, "wrong row count for `{predicate}`");
        }
    }

    #[tokio::test]
    async fn test_bloomfilter_distributed_segments_merge_and_query() {
        #[derive(serde::Serialize)]
        struct BloomParams {
            number_of_items: u64,
            probability: f64,
        }

        let mut dataset = gen_batch()
            .col("value", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(3), FragmentRowCount::from(8))
            .await
            .unwrap();

        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BloomFilter)
                .with_params(&BloomParams {
                    number_of_items: 4,
                    probability: 0.000_001,
                });
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 3);
        let mut staged = Vec::with_capacity(fragments.len());
        for fragment in &fragments {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BloomFilter, &params)
                    .name("value_bloom_segments".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        let mut future_segment = staged[1].clone();
        future_segment.dataset_version = dataset.manifest.version + 1;
        let error = dataset
            .merge_existing_index_segments(vec![staged[0].clone(), future_segment])
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("future dataset version"),
            "unexpected merge error: {error}"
        );

        dataset
            .commit_existing_index_segments("value_bloom_segments", "value", staged.clone())
            .await
            .unwrap();
        let logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "value",
            "value_bloom_segments",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert_eq!(
            logical.calculate_included_frags().await.unwrap(),
            dataset.fragment_bitmap().as_ref().clone()
        );

        let mut trimmed = staged.clone();
        trimmed[0].fragment_bitmap = Some(RoaringBitmap::new());
        let trimmed_merged = dataset
            .merge_existing_index_segments(trimmed)
            .await
            .unwrap();
        assert_eq!(
            trimmed_merged.fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter(fragments[1..].iter().map(|fragment| fragment.id() as u32))
        );

        let incompatible_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BloomFilter)
                .with_params(&BloomParams {
                    number_of_items: 8,
                    probability: 0.01,
                });
        let incompatible = CreateIndexBuilder::new(
            &mut dataset,
            &["value"],
            IndexType::BloomFilter,
            &incompatible_params,
        )
        .name("value_bloom_incompatible".to_string())
        .fragments(vec![fragments[1].id() as u32])
        .execute_uncommitted()
        .await
        .unwrap();
        let err = dataset
            .merge_existing_index_segments(vec![staged[0].clone(), incompatible])
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("different parameters: number_of_items=4"),
            "unexpected merge error: {err}"
        );

        let merge_version = dataset.manifest.version;
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        assert_eq!(merged.dataset_version, merge_version);
        assert_eq!(
            merged.fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
        assert!(
            merged
                .index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("BloomFilterIndexDetails")
        );
        dataset
            .commit_existing_index_segments("value_bloom_merged", "value", vec![merged])
            .await
            .unwrap();
        let committed = dataset
            .load_indices_by_name("value_bloom_merged")
            .await
            .unwrap();
        assert_eq!(committed[0].dataset_version, merge_version);
        let merged_logical = crate::index::scalar_logical::open_named_scalar_index(
            &dataset,
            "value",
            "value_bloom_merged",
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let candidates = merged_logical
            .search(
                &BloomFilterQuery::Equals(ScalarValue::Int32(Some(17))),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        assert!(
            candidates
                .row_addrs()
                .true_rows()
                .row_addrs()
                .unwrap()
                .map(u64::from)
                .any(|row_addr| row_addr == (2_u64 << 32) + 1)
        );

        let result = dataset
            .scan()
            .filter("value = 17")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(result["value"].as_primitive::<Int32Type>().value(0), 17);
    }

    #[tokio::test]
    async fn test_vector_execute_uncommitted_segments_commit_without_staging() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(256),
                lance_datagen::BatchCount::from(4),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            prepare_vector_ivf(&dataset, "vector").await,
        );
        let mut input_segments = Vec::new();

        for fragment in &fragments {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            let segment_index = dataset
                .indices_dir()
                .clone()
                .join(segment.uuid.to_string())
                .join(lance_index::INDEX_FILE_NAME);
            assert!(
                dataset
                    .table_state
                    .storage
                    .as_ref()
                    .exists(&segment_index)
                    .await
                    .unwrap()
            );
            input_segments.push(segment);
        }

        let segments = input_segments.clone();
        assert_eq!(segments.len(), fragments.len());
        let mut built_segment_ids = segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        built_segment_ids.sort();
        let mut input_segment_ids = input_segments
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        input_segment_ids.sort();
        assert_eq!(built_segment_ids, input_segment_ids);

        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(indices.len(), fragments.len());

        let query_batch = dataset
            .scan()
            .project(&["vector"] as &[&str])
            .unwrap()
            .limit(Some(4), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let q = query_batch["vector"].as_fixed_size_list().value(0);
        let result = dataset
            .scan()
            .project(&["_rowid"] as &[&str])
            .unwrap()
            .nearest("vector", q.as_ref(), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert!(result.num_rows() > 0);
    }

    #[tokio::test]
    async fn test_vector_explicit_all_fragments_uses_full_build_without_precomputed_ivf() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragment_ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        assert!(fragment_ids.len() >= 2);

        let mut params = VectorIndexParams::ivf_pq(2, 8, 1, MetricType::L2, 10);
        params.version(crate::index::vector::IndexFileVersion::Legacy);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                .name("vector_idx".to_string())
                .fragments(fragment_ids)
                .execute_uncommitted()
                .await
                .unwrap();

        assert_eq!(
            segment.fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
    }

    #[tokio::test]
    async fn test_vector_precomputed_ivf_num_partitions_mismatch_errors() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let mut ivf_params = prepare_vector_ivf(&dataset, "vector").await;
        let centroid_count = ivf_params.centroids.as_ref().unwrap().len();
        ivf_params.num_partitions = Some(centroid_count + 1);
        let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf_params);

        let err = CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
            .name("vector_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap_err();

        assert!(
            err.to_string().contains(&format!(
                "num_partitions {} does not match precomputed IVF centroids length {}",
                centroid_count + 1,
                centroid_count
            )),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_vector_subset_legacy_ivf_pq_rejects_filtered_build() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);
        let mut params = VectorIndexParams::ivf_pq(2, 8, 1, MetricType::L2, 10);
        params.version(crate::index::vector::IndexFileVersion::Legacy);

        let err = CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
            .name("vector_idx".to_string())
            .fragments(vec![fragments[0].id() as u32])
            .execute_uncommitted()
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("filtered IVF_PQ builds do not support legacy format"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_vector_subset_fragments_train_without_precomputed_ivf() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 3);
        let selected = vec![
            fragments[1].id() as u32,
            fragments[0].id() as u32,
            fragments[1].id() as u32,
        ];
        let expected_bitmap = selected.iter().copied().collect::<roaring::RoaringBitmap>();

        let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                .name("vector_idx".to_string())
                .fragments(selected)
                .execute_uncommitted()
                .await
                .unwrap();

        assert_eq!(segment.fragment_bitmap.as_ref().unwrap(), &expected_bitmap);
    }

    #[tokio::test]
    async fn test_vector_merge_rejects_independently_trained_fragment_segments() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);

        let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
        let mut segments = Vec::new();
        for fragment in fragments.iter().take(2) {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            segments.push(segment);
        }

        let err = dataset
            .merge_existing_index_segments(segments)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("IVF centroids mismatch across shards"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_vector_optimize_rejects_independently_trained_fragment_segments() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);

        let params = VectorIndexParams::ivf_flat(2, DistanceType::L2);
        let mut segments = Vec::new();
        for fragment in fragments.iter().take(2) {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            segments.push(segment);
        }
        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();

        let version_before_optimize = dataset.version().version;
        let segments_before_optimize = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let err = dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("vector index segments do not share IVF centroids"),
            "unexpected error: {err}"
        );
        assert_eq!(dataset.version().version, version_before_optimize);
        assert_eq!(
            dataset.load_indices_by_name("vector_idx").await.unwrap(),
            segments_before_optimize,
            "an incompatible merge must not partially commit index metadata"
        );
    }

    #[tokio::test]
    async fn test_vector_optimize_only_validates_requested_compatible_suffix() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;
        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 4);
        let tail_start = fragments.len() - 2;

        let mut independent_ivf = IvfBuildParams::new(2);
        independent_ivf.max_iters = 7;
        let independent_params =
            VectorIndexParams::with_ivf_flat_params(DistanceType::L2, independent_ivf);
        let independent_segment = CreateIndexBuilder::new(
            &mut dataset,
            &["vector"],
            IndexType::Vector,
            &independent_params,
        )
        .name("vector_idx".to_string())
        .fragments(
            fragments[..tail_start]
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect(),
        )
        .execute_uncommitted()
        .await
        .unwrap();

        let mut shared_ivf = prepare_vector_ivf(&dataset, "vector").await;
        shared_ivf.max_iters = 13;
        let shared_params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, shared_ivf);
        let mut compatible_tail = Vec::new();
        for fragment in fragments.iter().skip(tail_start) {
            compatible_tail.push(
                CreateIndexBuilder::new(
                    &mut dataset,
                    &["vector"],
                    IndexType::Vector,
                    &shared_params,
                )
                .name("vector_idx".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
            );
        }

        let independent_uuid = independent_segment.uuid;
        let tail_uuids = compatible_tail
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        let expected_merged_fragments = compatible_tail
            .iter()
            .flat_map(|segment| segment.fragment_bitmap.as_ref().unwrap().iter())
            .collect::<RoaringBitmap>();
        let expected_merged_details = compatible_tail.last().unwrap().index_details.clone();
        assert_ne!(
            independent_segment.index_details, expected_merged_details,
            "test setup must distinguish base and suffix metadata"
        );
        let mut segments = vec![independent_segment];
        segments.extend(compatible_tail);
        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();

        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();

        let optimized = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(optimized.len(), 2);
        assert!(
            optimized
                .iter()
                .any(|segment| segment.uuid == independent_uuid),
            "the incompatible base segment must not participate in the requested suffix merge"
        );
        assert!(
            tail_uuids
                .iter()
                .all(|uuid| optimized.iter().all(|segment| segment.uuid != *uuid)),
            "both compatible suffix segments must be replaced"
        );
        let merged = optimized
            .iter()
            .find(|segment| segment.uuid != independent_uuid)
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref().unwrap(),
            &expected_merged_fragments
        );
        assert_eq!(
            merged.index_details, expected_merged_details,
            "merged metadata must come from the selected suffix, not an incompatible base segment"
        );
    }

    #[tokio::test]
    async fn test_vector_empty_fragments_with_precomputed_ivf_builds_empty_segment() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let mut dataset = write_vector_fragment_dataset(&dataset_uri).await;

        let mut ivf_params = prepare_vector_ivf(&dataset, "vector").await;
        let expected_partitions = ivf_params.centroids.as_ref().unwrap().len();
        ivf_params.num_partitions = None;
        let params = VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf_params);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                .name("vector_idx".to_string())
                .fragments(vec![])
                .execute_uncommitted()
                .await
                .unwrap();

        assert!(segment.fragment_bitmap.as_ref().unwrap().is_empty());
        dataset
            .commit_existing_index_segments("vector_idx", "vector", vec![segment])
            .await
            .unwrap();
        let logical_index = dataset
            .open_logical_vector_index("vector", "vector_idx")
            .await
            .unwrap();
        let metadata = logical_index.metadatas().next().unwrap();
        assert_eq!(
            logical_index.as_ivf().unwrap().num_partitions_per_segment(),
            vec![(metadata.uuid, expected_partitions)]
        );
        let stats = dataset
            .index_scan_statistics(
                "vector_idx",
                IndexScanStatisticsOptions::default().with_segment_stats(true),
            )
            .await
            .unwrap();
        let coverage = stats.coverage.unwrap();
        assert_eq!(coverage.covered_fragment_live_rows, Some(0));
        let ivf = stats.segments[0].ivf.as_ref().unwrap();
        assert_eq!(ivf.indexed_vector_entries, 0);
        assert_eq!(ivf.partition_entry_counts, vec![0; expected_partitions]);
    }

    #[tokio::test]
    async fn test_commit_existing_index_segments_vector_commits_multi_segment_logical_index() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(256),
                lance_datagen::BatchCount::from(4),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            prepare_vector_ivf(&dataset, "vector").await,
        );
        let mut input_segments = Vec::new();

        for fragment in fragments.iter().take(2) {
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            input_segments.push(segment);
        }

        let segments = input_segments;
        assert_eq!(segments.len(), 2);

        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(indices.len(), 2);
        let mut committed_fragment_sets = indices
            .iter()
            .map(|metadata| {
                metadata
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        committed_fragment_sets.sort();
        assert_eq!(committed_fragment_sets, vec![vec![0], vec![1]]);

        let query_batch = dataset
            .scan()
            .project(&["vector"] as &[&str])
            .unwrap()
            .limit(Some(4), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let q = query_batch["vector"].as_fixed_size_list().value(0);
        let result = dataset
            .scan()
            .project(&["_rowid"] as &[&str])
            .unwrap()
            .nearest("vector", q.as_ref(), 5)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert!(result.num_rows() > 0);
    }

    #[rstest]
    #[case::whole_fragment_delete(false)]
    #[case::whole_and_partial_delete(true)]
    #[tokio::test]
    async fn test_staged_vector_retry_after_delete_and_index_append(
        #[case] partial_deletion: bool,
    ) {
        let mut dataset = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(4.into()),
            )
            .into_dataset(
                "memory://",
                FragmentCount::from(3),
                FragmentRowCount::from(4),
            )
            .await
            .unwrap();
        let original = dataset.scan().try_into_batch().await.unwrap();
        // A deleted vector is the closest candidate unless deletion filtering
        // happens before the ANN top-k budget is consumed.
        let query = original["vector"].as_fixed_size_list().value(8);
        let centroids = FixedSizeListArray::try_new_from_values(
            arrow_array::Float32Array::from(vec![0.0f32; 4]),
            4,
        )
        .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap(),
        );
        let mut segments = Vec::new();
        for fragment in 0..3 {
            segments.push(
                dataset
                    .create_index_builder(&["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();
        let original_indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let replacement = dataset
            .merge_existing_index_segments(original_indices[1..].to_vec())
            .await
            .unwrap();
        let mut concurrent = dataset.clone();
        concurrent
            .delete(if partial_deletion {
                "id >= 8 OR id = 0 OR id = 4"
            } else {
                "id >= 8"
            })
            .await
            .unwrap();
        let append = gen_batch()
            .col("id", lance_datagen::array::step_custom::<Int32Type>(12, 1))
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(4.into()),
            )
            .into_batch_rows(3.into())
            .unwrap();
        concurrent = crate::dataset::InsertBuilder::new(Arc::new(concurrent))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![append])
            .await
            .unwrap();
        concurrent
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let append_index = concurrent
            .load_indices_by_name("vector_idx")
            .await
            .unwrap()
            .last()
            .unwrap()
            .clone();
        let error = dataset
            .commit_existing_index_segments("vector_idx", "vector", vec![replacement.clone()])
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("CreateIndex"));

        // Retry the exact same physical output at the latest version: no build,
        // model training, or index rewrite is needed after the conflict.
        concurrent
            .commit_existing_index_segments("vector_idx", "vector", vec![replacement.clone()])
            .await
            .unwrap();
        let indices = concurrent.load_indices_by_name("vector_idx").await.unwrap();
        assert!(
            indices.contains(&original_indices[0]),
            "base metadata changed"
        );
        assert!(
            indices.contains(&append_index),
            "concurrent append index changed"
        );
        let committed = indices
            .iter()
            .find(|index| index.uuid == replacement.uuid)
            .unwrap();
        assert_eq!(
            committed.fragment_bitmap,
            Some(RoaringBitmap::from_iter([1]))
        );
        assert_eq!(committed.files, replacement.files);
        let expected_rows = if partial_deletion { 9 } else { 11 };
        let mut flat = concurrent.scan();
        flat.nearest("vector", query.as_ref(), expected_rows)
            .unwrap()
            .use_index(false);
        let expected = flat.try_into_batch().await.unwrap();
        assert_eq!(expected.num_rows(), expected_rows);
        let expected_ids: BTreeSet<_> = expected["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();
        for fast_search in [false, true] {
            let mut scan = concurrent.scan();
            scan.nearest("vector", query.as_ref(), expected_rows)
                .unwrap()
                .minimum_nprobes(1)
                .maximum_nprobes(1)
                .refine(1);
            if fast_search {
                scan.fast_search();
            }
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ANNSubIndex"), "{plan}");
            let actual = scan.try_into_batch().await.unwrap();
            let actual_ids: BTreeSet<_> = actual["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect();
            assert_eq!(actual.num_rows(), expected_rows);
            assert_eq!(
                actual_ids, expected_ids,
                "indexed recall must be 1.0 without duplicates"
            );
        }
    }

    #[tokio::test]
    async fn test_commit_existing_index_segments_rejects_vector_segments_without_index_details() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(256),
                lance_datagen::BatchCount::from(4),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        assert!(fragments.len() >= 2);
        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            prepare_vector_ivf(&dataset, "vector").await,
        );
        let mut input_segments = Vec::new();

        for fragment in fragments.iter().take(2) {
            let mut segment =
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name("vector_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            segment.index_details = None;
            input_segments.push(segment);
        }

        let err = dataset
            .commit_existing_index_segments("vector_idx", "vector", input_segments)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("missing index details"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_commit_existing_index_segments_fts() {
        let batch = arrow_array::record_batch!(("text", Utf8, vec!["match"; 4])).unwrap();
        let batches = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            batches,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                max_rows_per_group: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = InvertedIndexParams::default();
        let original_version = dataset.manifest.version;
        let mut segments = Vec::new();
        for fragment in dataset.get_fragments() {
            let fragment_id = fragment.id() as u32;
            let segment = dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".into())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap();
            let files = segment.files.as_ref().unwrap();
            assert!(
                files
                    .iter()
                    .any(|file| file.path == lance_index::scalar::inverted::METADATA_FILE)
            );
            assert!(files.iter().all(|file| !file.path.starts_with("staging/")));
            let index = crate::index::scalar::open_scalar_index(
                &dataset,
                "text",
                &segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let query = TokenQuery::TokensContains("match".into());
            let rows = match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
                SearchResult::Exact(rows) | SearchResult::AtMost(rows) => rows,
                other => panic!("unexpected FTS search result: {other:?}"),
            };
            let hits: Vec<_> = rows.true_rows().row_addrs().unwrap().collect();
            assert_eq!(hits.len(), 2);
            assert!(hits.iter().all(|row| row.fragment_id() == fragment_id));
            segments.push(segment);
        }
        assert_eq!(segments.len(), 2);
        assert_ne!(segments[0].uuid, segments[1].uuid);
        assert_eq!(dataset.manifest.version, original_version);

        dataset
            .commit_existing_index_segments("text_idx", "text", segments)
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("text_idx")
                .await
                .unwrap()
                .len(),
            2
        );
    }

    /// A merge whose staged fragments are only *partly* retired still needs the
    /// mapping: intersecting the retired half away would drop its rows while the
    /// surviving half made the coverage look healthy.
    #[tokio::test]
    async fn test_merge_uncommitted_segments_partly_retired_by_compaction() {
        // Two undersized fragments and one already at the compaction target, so
        // compaction rewrites the pair and leaves the third alone.
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(2),
                lance_datagen::BatchCount::from(2),
            );
        let test_dir = tempfile::tempdir().unwrap();
        let dataset_uri = test_dir.path().to_str().unwrap();
        Dataset::write(
            reader,
            dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(4),
                lance_datagen::BatchCount::from(1),
            );
        let mut dataset = Dataset::write(
            reader,
            dataset_uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 4,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let staged_fragments = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        let staged = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name("in_flight".to_string())
            .fragments(staged_fragments.clone())
            .execute_uncommitted()
            .await
            .unwrap();

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("committed".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        // Two rows per fragment against a four-row target pairs some fragments
        // and leaves at least one alone.
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let staged_coverage = staged.fragment_bitmap.clone().unwrap();
        let live = dataset.fragment_bitmap().as_ref();
        assert!(
            !staged_coverage.is_subset(live) && !staged_coverage.is_disjoint(live),
            "precondition: the staged coverage must be partly retired, staged {staged_coverage:?} live {live:?}"
        );

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("committed".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap();

        let merged = dataset
            .merge_existing_index_segments(vec![staged])
            .await
            .unwrap();

        let coverage = merged
            .fragment_bitmap
            .as_ref()
            .expect("a merged segment records its coverage");
        assert_eq!(
            coverage,
            &(&staged_coverage & dataset.fragment_bitmap().as_ref()),
            "with no applicable mapping the claim is exactly the staged fragments still live"
        );
        assert!(
            !coverage.is_empty(),
            "the surviving fragment must still be covered"
        );
    }

    /// Trimming the fragment reuse index drops the mapping a staged segment still
    /// needs: the trim only asks committed indices whether they have caught up,
    /// and a staged segment is committed to nothing.
    ///
    /// The merge must not claim the compacted fragment. Row addresses come from
    /// the dataset's own mapping, which no longer has the link, so claiming it
    /// would assert coverage the index cannot serve and suppress the scan those
    /// rows need. Coverage shrinks instead, and what it claims it can serve.
    #[tokio::test]
    async fn test_merge_uncommitted_segments_after_the_reuse_mapping_was_trimmed() {
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(2),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        // Both fragments, so the staged coverage owns the whole rewrite group and
        // only the trim can stop it from being remapped.
        let staged_fragments = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        let staged = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name("in_flight".to_string())
            .fragments(staged_fragments)
            .execute_uncommitted()
            .await
            .unwrap();

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("committed".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Catch the committed index up so the trim sees nothing still needing the
        // mapping. Rebuilding it commits at the current version, which clears the
        // stale-version gate a retrain alone leaves in place.
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("committed".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap();
        assert!(
            dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .is_none_or(
                    |index| !crate::index::append::fragment_reuse_affects_segments(
                        &index,
                        std::iter::once(&staged)
                    )
                ),
            "precondition: the trim dropped the mapping the staged segment still needs"
        );

        let warnings = CapturedWarnings::default();
        let merged = {
            let subscriber = tracing_subscriber::registry().with(warnings.clone());
            let _guard = tracing::subscriber::set_default(subscriber);
            dataset
                .merge_existing_index_segments(vec![staged])
                .await
                .unwrap()
        };

        let coverage = merged
            .fragment_bitmap
            .as_ref()
            .expect("a merged segment records its coverage");
        assert!(
            coverage.is_disjoint(dataset.fragment_bitmap().as_ref()),
            "a merge with no applicable mapping must not claim live fragments, got {coverage:?}"
        );
        assert!(
            warnings.contains("no applicable reuse mapping"),
            "dropping those rows from the index must be reported, got {:?}",
            warnings.messages()
        );

        // Whatever it does claim, it has to be able to serve.
        let index =
            crate::index::scalar::open_scalar_index(&dataset, "id", &merged, &NoOpMetricsCollector)
                .await
                .unwrap();
        let result = index
            .search(
                &SargableQuery::Range(std::ops::Bound::Unbounded, std::ops::Bound::Unbounded)
                    as &dyn AnyQuery,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let rows = match result {
            SearchResult::Exact(rows) => rows,
            other => panic!("unexpected search result: {other:?}"),
        };
        let row_addrs = rows.true_rows().row_addrs().unwrap().collect::<Vec<_>>();
        assert!(
            row_addrs
                .iter()
                .all(|row_addr| coverage
                    .contains(RowAddress::from(u64::from(*row_addr)).fragment_id())),
            "the merged index must only return rows on fragments it claims"
        );
    }

    /// Segments that together cover only part of a rewrite group cannot claim the
    /// fragment that group produced: it holds rows no segment indexed. The merge
    /// covers nothing rather than over-claiming.
    #[tokio::test]
    async fn test_merge_uncommitted_segments_partly_covering_a_rewrite_group() {
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(2),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        // Only the first fragment is staged, so the pair compaction rewrites
        // together is half indexed.
        let first_fragment = dataset.get_fragments()[0].id() as u32;
        let staged = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name("in_flight".to_string())
            .fragments(vec![first_fragment])
            .execute_uncommitted()
            .await
            .unwrap();

        // Compaction needs an indexed group to write fragment-reuse metadata.
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("committed".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);

        let warnings = CapturedWarnings::default();
        let merged = {
            let subscriber = tracing_subscriber::registry().with(warnings.clone());
            let _guard = tracing::subscriber::set_default(subscriber);
            dataset
                .merge_existing_index_segments(vec![staged])
                .await
                .unwrap()
        };

        let coverage = merged
            .fragment_bitmap
            .as_ref()
            .expect("a merged segment records its coverage");
        assert!(
            coverage.is_empty(),
            "a half-covered rewrite group must not be claimed, got {coverage:?}"
        );
        assert!(
            warnings.contains("Merged index covers no rows"),
            "losing the group to a straddle must be reported, got {:?}",
            warnings.messages()
        );
    }

    #[rstest]
    #[case::bitmap(IndexType::Bitmap)]
    #[case::btree(IndexType::BTree)]
    #[case::zonemap(IndexType::ZoneMap)]
    #[case::bloomfilter(IndexType::BloomFilter)]
    #[case::ngram(IndexType::NGram)]
    #[case::fm(IndexType::Fm)]
    #[case::inverted(IndexType::Inverted)]
    #[case::label_list(IndexType::LabelList)]
    #[tokio::test]
    async fn test_merge_uncommitted_segments_across_deferred_compaction(
        #[case] index_type: IndexType,
    ) {
        let column = match index_type {
            IndexType::NGram | IndexType::Fm | IndexType::Inverted => "text",
            IndexType::LabelList => "labels",
            _ => "id",
        };
        let query: Box<dyn AnyQuery> = match index_type {
            IndexType::NGram | IndexType::Fm => {
                Box::new(TextQuery::StringContains("document".to_string()))
            }
            IndexType::Inverted => Box::new(TokenQuery::TokensContains("document".to_string())),
            IndexType::LabelList => {
                Box::new(LabelListQuery::HasAnyLabel(vec![ScalarValue::Int32(Some(
                    1,
                ))]))
            }
            IndexType::BloomFilter => Box::new(BloomFilterQuery::IsIn(Arc::new(
                arrow_array::Int32Array::from_iter_values(0..4),
            ))),
            _ => Box::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(0))),
                Bound::Excluded(ScalarValue::Int32(Some(4))),
            )),
        };
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "text",
                lance_datagen::array::fill_utf8("document".to_string()),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(2),
                lance_datagen::BatchCount::from(2),
            );
        let mut fields = reader.schema().fields().to_vec();
        fields.push(Arc::new(ArrowField::new(
            "labels",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            false,
        )));
        let schema = Arc::new(ArrowSchema::new(fields));
        let batch_schema = schema.clone();
        let batches = reader.map(move |batch| {
            let batch = batch.unwrap();
            let labels = ListArray::from_iter_primitive::<Int32Type, _, _>(
                (0..batch.num_rows()).map(|_| Some(vec![Some(1)])),
            );
            let mut columns = batch.columns().to_vec();
            columns.push(Arc::new(labels));
            RecordBatch::try_new(batch_schema.clone(), columns)
        });
        let reader = RecordBatchIterator::new(batches, schema);
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let params = ScalarIndexParams::for_builtin(index_type.try_into().unwrap());
        let fragment_groups = if index_type == IndexType::Fm {
            vec![
                dataset
                    .get_fragments()
                    .iter()
                    .map(|fragment| fragment.id() as u32)
                    .collect(),
            ]
        } else {
            dataset
                .get_fragments()
                .iter()
                .map(|fragment| vec![fragment.id() as u32])
                .collect()
        };
        let mut segments = Vec::with_capacity(fragment_groups.len());
        for fragment_group in fragment_groups {
            segments.push(
                CreateIndexBuilder::new(&mut dataset, &[column], index_type, &params)
                    .name("in_flight".to_string())
                    .fragments(fragment_group)
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }

        // Compaction needs an indexed group to write fragment-reuse metadata.
        // One committed segment keeps both fragments in the same compaction bin.
        dataset
            .create_index(
                &[column],
                index_type,
                Some("committed".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();

        for compact in [false, true] {
            if compact {
                crate::dataset::optimize::compact_files(
                    &mut dataset,
                    crate::dataset::optimize::CompactionOptions {
                        target_rows_per_fragment: 4,
                        defer_index_remap: true,
                        ..Default::default()
                    },
                    None,
                )
                .await
                .unwrap();
                assert_eq!(dataset.get_fragments().len(), 1);
                assert!(dataset.get_fragments()[0].id() > 1);
                assert_eq!(dataset.count_rows(None).await.unwrap(), 4);
            }

            let merged = dataset
                .merge_existing_index_segments(segments.clone())
                .await
                .unwrap();
            // Query the output directly so a scan cannot use the committed
            // scaffolding index or fall back to reading unindexed fragments.
            let index = crate::index::scalar::open_scalar_index(
                &dataset,
                column,
                &merged,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let result = index
                .search(query.as_ref(), &NoOpMetricsCollector)
                .await
                .unwrap();
            let rows = match result {
                SearchResult::Exact(rows) => rows,
                // These queries return candidates; every fixture row is a true match.
                SearchResult::AtMost(rows)
                    if matches!(
                        index_type,
                        IndexType::ZoneMap
                            | IndexType::BloomFilter
                            | IndexType::NGram
                            | IndexType::Inverted
                    ) =>
                {
                    rows
                }
                other => panic!("unexpected {index_type:?} search result: {other:?}"),
            };
            let row_addrs = rows.true_rows().row_addrs().unwrap().collect::<Vec<_>>();
            assert_eq!(
                row_addrs.len(),
                4,
                "{index_type:?} merge lost rows (compacted: {compact})"
            );
            assert!(
                row_addrs.iter().all(|row_addr| dataset
                    .fragment_bitmap()
                    .contains(RowAddress::from(u64::from(*row_addr)).fragment_id())),
                "{index_type:?} merge returned retired row addresses (compacted: {compact})"
            );
        }
    }

    #[tokio::test]
    async fn test_merge_existing_index_segments_supports_fts_segments() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let batches = RecordBatchIterator::new(
            vec![
                Ok(create_text_batch(0, 10)),
                Ok(create_text_batch(10, 20)),
                Ok(create_text_batch(20, 30)),
            ],
            create_text_batch(0, 1).schema(),
        );
        let mut dataset = Dataset::write(
            batches,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 10,
                max_rows_per_group: 5,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params = InvertedIndexParams::default();
        let mut input_segments = Vec::new();
        let mut expected_fragments = roaring::RoaringBitmap::new();
        for fragment in dataset.get_fragments() {
            expected_fragments.insert(fragment.id() as u32);
            let segment =
                CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
                    .name("text_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap();
            input_segments.push(segment);
        }

        let merged = dataset
            .merge_existing_index_segments(input_segments)
            .await
            .unwrap();
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .expect("merged FTS segment should have fragment coverage"),
            &expected_fragments
        );
        assert!(
            merged
                .index_details
                .as_ref()
                .expect("merged FTS segment should have index details")
                .type_url
                .ends_with("InvertedIndexDetails")
        );

        dataset
            .commit_existing_index_segments("text_idx", "text", vec![merged])
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(indices.len(), 1);

        let results = dataset
            .scan()
            .full_text_search(FullTextSearchQuery::new("document".to_string()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(results.num_rows(), 20);
    }

    #[tokio::test]
    async fn test_btree_merge_existing_index_segments() {
        use datafusion::common::ScalarValue;
        use lance_index::scalar::{SargableQuery, SearchResult};
        use std::ops::Bound;

        // Open `segment` and count rows whose `id` falls in `[lo, hi)`.
        async fn count_in_range(
            dataset: &Dataset,
            segment: &IndexMetadata,
            lo: i32,
            hi: i32,
        ) -> usize {
            let field_path = dataset.schema().field_path(segment.fields[0]).unwrap();
            let index = crate::index::scalar::open_scalar_index(
                dataset,
                &field_path,
                segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let query = SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(lo))),
                Bound::Excluded(ScalarValue::Int32(Some(hi))),
            );
            match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
                SearchResult::Exact(row_addrs) => {
                    row_addrs.true_rows().row_addrs().unwrap().count()
                }
                other => panic!("expected exact result, got {other:?}"),
            }
        }

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        // 128 rows across two 64-row fragments. Stable row ids so the
        // retired-fragment filter below exercises the exact row-id allow-list.
        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_reader_rows(
                lance_datagen::RowCount::from(64),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // One staged BTree segment per fragment, committed as a multi-segment
        // logical index.
        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
                    .name("id_btree".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("id_btree", "id", staged)
            .await
            .unwrap();

        // Phase 1 — healthy merge: the two per-fragment segments consolidate
        // into a single canonical segment covering both fragments, and a range
        // spanning both (ids 50..100) returns every matching row.
        let merged = dataset
            .merge_existing_index_segments(dataset.load_indices_by_name("id_btree").await.unwrap())
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref().unwrap(),
            &roaring::RoaringBitmap::from_iter([0u32, 1])
        );
        assert!(
            merged
                .index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("BTreeIndexDetails")
        );
        assert_eq!(count_in_range(&dataset, &merged, 50, 100).await, 50);

        // Phase 2 — retire fragment 0: delete >10% of its rows so compaction
        // rewrites only frag 0 (frag 1 has no deletions and is at target size).
        // The committed per-fragment segment now claims a fragment the dataset
        // no longer has.
        dataset.delete("id < 16").await.unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 64,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let live_frags: roaring::RoaringBitmap = dataset
            .get_fragments()
            .iter()
            .map(|f| f.id() as u32)
            .collect();
        assert!(!live_frags.contains(0), "compaction should retire frag 0");

        // Filtered merge: coverage drops the retired fragment but keeps the
        // live one, and the merged page data does not leak the retired row ids
        // (ids < 16 lived only in frag 0, so the range now returns nothing).
        let merged = dataset
            .merge_existing_index_segments(dataset.load_indices_by_name("id_btree").await.unwrap())
            .await
            .unwrap();
        let coverage = merged.fragment_bitmap.as_ref().unwrap();
        assert!(!coverage.contains(0), "must drop retired frag 0");
        assert!(coverage.contains(1), "must keep live frag 1");
        assert_eq!(
            count_in_range(&dataset, &merged, 0, 16).await,
            0,
            "must filter retired-fragment row ids"
        );
    }

    // Distributed LabelList build: one segment per fragment via
    // `execute_uncommitted`, then `merge_existing_index_segments` consolidates them
    // into a single canonical segment that answers `array_has_any` across all rows.
    #[tokio::test]
    async fn test_label_list_merge_existing_index_segments() {
        use lance_index::scalar::{LabelListQuery, SearchResult};

        // Open `segment` and count rows whose `labels` list contains `label`.
        async fn count_has_any(dataset: &Dataset, segment: &IndexMetadata, label: i64) -> usize {
            let field_path = dataset.schema().field_path(segment.fields[0]).unwrap();
            let index = crate::index::scalar::open_scalar_index(
                dataset,
                &field_path,
                segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Int64(Some(label))]);
            match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
                SearchResult::Exact(row_addrs) => {
                    row_addrs.true_rows().row_addrs().unwrap().count()
                }
                other => panic!("expected exact result, got {other:?}"),
            }
        }

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        // 4000 rows across two 2000-row fragments; each `labels` list cycles over 1..=5.
        let mut dataset = gen_batch()
            .col(
                "labels",
                lance_datagen::array::rand_list_any(
                    lance_datagen::array::cycle::<arrow::datatypes::Int64Type>(vec![1, 2, 3, 4, 5]),
                    false,
                ),
            )
            .into_dataset(
                &dataset_uri,
                FragmentCount::from(2),
                FragmentRowCount::from(2000),
            )
            .await
            .unwrap();

        // Ground truth via a full scan before any index exists.
        let expected = dataset
            .scan()
            .project(&["labels"])
            .unwrap()
            .filter("array_has_any(labels, [3])")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert!(
            expected > 0,
            "test dataset must contain at least one row whose labels include 3"
        );

        // One LabelList segment per fragment, committed as a multi-segment index.
        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["labels"], IndexType::LabelList, &params)
                    .name("labels_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("labels_idx", "labels", staged)
            .await
            .unwrap();

        // Merge the two per-fragment segments into a single segment covering both.
        let merged = dataset
            .merge_existing_index_segments(
                dataset.load_indices_by_name("labels_idx").await.unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref().unwrap(),
            &roaring::RoaringBitmap::from_iter([0u32, 1])
        );
        assert!(
            merged
                .index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("LabelListIndexDetails")
        );
        // The merged segment returns every row whose labels include 3 across both
        // fragments — i.e. the per-fragment bitmaps and null sets were unioned.
        assert_eq!(count_has_any(&dataset, &merged, 3).await, expected);
    }

    fn label_list_batch(labels: Vec<Option<Vec<Option<i64>>>>) -> (Arc<ArrowSchema>, RecordBatch) {
        let labels = ListArray::from_iter_primitive::<Int64Type, _, _>(labels);
        let row_count = labels.len();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("labels", labels.data_type().clone(), true),
        ]));
        let ids = Int32Array::from_iter_values((0..row_count).map(|id| id as i32));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(labels)]).unwrap();
        (schema, batch)
    }

    /// `merge_existing_index_segments` for Bitmap, with segments that each cover
    /// two fragments and an old-data filter that actually removes rows.
    ///
    /// The other Bitmap merge tests go through `optimize_indices` and build one
    /// segment per fragment, so this is the only coverage of the distributed-build
    /// entry point, and of a segment whose coverage is wider than one fragment.
    /// Bitmap is now address-domain (see `BITMAP_ROW_ADDR_DOMAIN_VERSION`), so
    /// -- like BTree -- its old-data filter is the coarse `Fragments` kind: a
    /// fragment with any live rows still contributes every one of its postings,
    /// deleted or not (masked at scan time instead, via the deletion vector).
    /// The delete below empties a whole fragment so the filter still has
    /// something real to exclude.
    #[tokio::test]
    async fn test_bitmap_merge_existing_index_segments_multi_fragment() {
        async fn count_value(dataset: &Dataset, segment: &IndexMetadata, value: &str) -> usize {
            let field_path = dataset.schema().field_path(segment.fields[0]).unwrap();
            let index = crate::index::scalar::open_scalar_index(
                dataset,
                &field_path,
                segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let query = SargableQuery::Equals(ScalarValue::Utf8(Some(value.to_string())));
            match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
                SearchResult::Exact(row_ids) => row_ids.true_rows().row_addrs().unwrap().count(),
                other => panic!("expected exact result, got {other:?}"),
            }
        }

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        // 16 rows over four 4-row fragments; `cat` cycles A/B/C/D, so four each.
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("cat", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..16)),
                Arc::new(StringArray::from_iter_values(
                    (0..16).map(|i| ["A", "B", "C", "D"][(i % 4) as usize]),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 4);

        // Two segments, each covering two fragments.
        let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::Bitmap);
        let mut staged = Vec::with_capacity(2);
        for fragments in [vec![0u32, 1], vec![2, 3]] {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["cat"], IndexType::Bitmap, &params)
                    .name("cat_idx".to_string())
                    .fragments(fragments)
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("cat_idx", "cat", staged)
            .await
            .unwrap();

        // Empties fragment 0 entirely (one of each category), so the coarse
        // Fragments filter actually excludes something.
        dataset.delete("id < 4").await.unwrap();

        let merged = dataset
            .merge_existing_index_segments(dataset.load_indices_by_name("cat_idx").await.unwrap())
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref(),
            Some(&(1..4u32).collect::<RoaringBitmap>()),
            "the merged segment must cover every fragment the sources did, minus the one emptied"
        );

        for (value, expected) in [("A", 3), ("B", 3), ("C", 3), ("D", 3)] {
            assert_eq!(
                count_value(&dataset, &merged, value).await,
                expected,
                "wrong row count for cat = {value} after merging multi-fragment segments"
            );
        }

        // A partial delete -- one row out of a fragment (2) that otherwise
        // stays live -- is the case the coarse `Fragments` filter does NOT
        // exclude from the merged postings: row 9 (cat = 'B') stays in
        // `merged`'s bitmap for 'B', so this only passes end to end if the
        // scanner's own deletion vector, not the index, is what masks it.
        dataset.delete("id = 9").await.unwrap();
        let mut scanner = dataset.scan();
        scanner.filter("cat = 'B'").unwrap();
        scanner.project(&["id"]).unwrap();
        scanner.use_scalar_index(true);
        let ids = scanner.try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values()
            .to_vec();
        assert_eq!(
            ids,
            vec![5, 13],
            "the scanner must mask row 9 via the deletion vector even though the coarse \
             Fragments filter leaves its posting in the merged segment"
        );
    }

    #[tokio::test]
    async fn test_label_list_merge_existing_index_segments_drops_retired_fragments() {
        use lance_index::scalar::{LabelListQuery, SearchResult};

        async fn search_counts(
            dataset: &Dataset,
            segment: &IndexMetadata,
            label: i64,
        ) -> (usize, usize) {
            let field_path = dataset.schema().field_path(segment.fields[0]).unwrap();
            let index = crate::index::scalar::open_scalar_index(
                dataset,
                &field_path,
                segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
            let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Int64(Some(label))]);
            match index.search(&query, &NoOpMetricsCollector).await.unwrap() {
                SearchResult::Exact(row_addrs) => (
                    row_addrs.true_rows().row_addrs().unwrap().count(),
                    row_addrs.null_rows().row_addrs().unwrap().count(),
                ),
                other => panic!("expected exact result, got {other:?}"),
            }
        }

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let (schema, batch) = label_list_batch(vec![
            Some(vec![Some(1)]),
            None,
            Some(vec![Some(1)]),
            Some(vec![Some(1)]),
            Some(vec![Some(2)]),
            Some(vec![Some(2)]),
            Some(vec![Some(2)]),
            Some(vec![Some(2)]),
        ]);
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                mode: WriteMode::Overwrite,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
        let mut staged = Vec::new();
        for fragment in dataset.get_fragments() {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["labels"], IndexType::LabelList, &params)
                    .name("labels_retired_idx".to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("labels_retired_idx", "labels", staged)
            .await
            .unwrap();

        dataset.delete("id < 4").await.unwrap();
        crate::dataset::optimize::compact_files(
            &mut dataset,
            crate::dataset::optimize::CompactionOptions {
                target_rows_per_fragment: 4,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            !dataset.fragment_bitmap().contains(0),
            "compaction should retire fragment 0"
        );

        let merged = dataset
            .merge_existing_index_segments(
                dataset
                    .load_indices_by_name("labels_retired_idx")
                    .await
                    .unwrap(),
            )
            .await
            .unwrap();
        let coverage = merged.fragment_bitmap.as_ref().unwrap();
        assert!(!coverage.contains(0), "must drop retired frag 0");
        assert!(coverage.contains(1), "must keep live indexed frag 1");

        let (retired_true, _) = search_counts(&dataset, &merged, 1).await;
        assert_eq!(
            retired_true, 0,
            "must filter value bitmaps from retired fragments"
        );

        let (live_true, null_rows) = search_counts(&dataset, &merged, 2).await;
        assert_eq!(live_true, 4, "must keep live fragment rows");
        assert_eq!(
            null_rows, 0,
            "must filter list_nulls from retired fragments"
        );
    }

    #[tokio::test]
    async fn test_label_list_merge_rejects_nullable_segment_missing_null_metadata() {
        use crate::dataset::index::LanceIndexStoreExt;
        use lance_index::scalar::label_list::{
            BITMAP_LOOKUP_NAME, LABEL_LIST_NULLS_METADATA_KEY, LABEL_LIST_NULLS_MIN_VERSION,
        };
        use lance_index::scalar::lance_format::LanceIndexStore;
        use lance_index::scalar::{IndexStore, SearchResult};

        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());
        let (schema, batch) = label_list_batch(vec![
            Some(vec![Some(1)]),
            None,
            Some(vec![Some(2)]),
            Some(vec![Some(3)]),
        ]);
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["labels"], IndexType::LabelList, &params)
                .name("labels_legacy_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();

        let source_store = LanceIndexStore::from_dataset_for_existing(&dataset, &segment)
            .await
            .unwrap();
        let reader = source_store
            .open_index_file(BITMAP_LOOKUP_NAME)
            .await
            .unwrap();
        let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
        let source_schema: ArrowSchema = reader.schema().into();
        let schema_without_metadata = Arc::new(ArrowSchema::new(source_schema.fields().clone()));

        let legacy_uuid = Uuid::new_v4();
        let legacy_store = LanceIndexStore::from_dataset_for_new(&dataset, &legacy_uuid).unwrap();
        let mut writer = legacy_store
            .new_index_file(BITMAP_LOOKUP_NAME, schema_without_metadata)
            .await
            .unwrap();
        writer.write_record_batch(batch).await.unwrap();
        let legacy_file = writer.finish().await.unwrap();

        let mut legacy_segment = segment.clone();
        legacy_segment.uuid = legacy_uuid;
        legacy_segment.index_version = LABEL_LIST_NULLS_MIN_VERSION;
        legacy_segment.files = Some(lance_index::scalar::index_files_to_table(vec![legacy_file]));

        let err = dataset
            .merge_existing_index_segments(vec![legacy_segment.clone()])
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains(LABEL_LIST_NULLS_METADATA_KEY),
            "unexpected error: {err}"
        );

        // The old format legitimately omitted the buffer. Optimize must
        // recover the list nulls by scanning those rows.
        legacy_segment.index_version = LABEL_LIST_NULLS_MIN_VERSION - 1;
        dataset
            .commit_existing_index_segments("labels_legacy_idx", "labels", vec![legacy_segment])
            .await
            .unwrap();
        let (schema, batch) = label_list_batch(vec![Some(vec![Some(1)])]);
        dataset
            .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        let segments = dataset
            .load_indices_by_name("labels_legacy_idx")
            .await
            .unwrap();
        assert_eq!(segments.len(), 1);
        let index = crate::index::scalar::open_scalar_index(
            &dataset,
            "labels",
            &segments[0],
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Int64(Some(1))]);
        let SearchResult::Exact(matches) =
            index.search(&query, &NoOpMetricsCollector).await.unwrap()
        else {
            panic!("expected exact LabelList results");
        };
        assert_eq!(matches.true_rows().row_addrs().unwrap().count(), 2);
        assert_eq!(matches.null_rows().row_addrs().unwrap().count(), 1);
    }

    #[tokio::test]
    async fn test_commit_existing_index_supports_local_hnsw_segments() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(128),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                max_rows_per_file: 64,
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let uuid = Uuid::new_v4();
        let params = VectorIndexParams::ivf_hnsw(
            DistanceType::L2,
            prepare_vector_ivf(&dataset, "vector").await,
            HnswBuildParams::default(),
        );

        CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
            .name("vector_idx".to_string())
            .index_uuid(uuid)
            .execute_uncommitted()
            .await
            .unwrap();

        let source_dataset_version = dataset.manifest.version;
        dataset
            .commit_existing_index_segments(
                "vector_idx",
                "vector",
                vec![IndexSegment::new(
                    uuid,
                    dataset.fragment_bitmap().as_ref().clone(),
                    [dataset.schema().field("vector").unwrap().id],
                    Arc::new(vector_index_details(&params, None)),
                    IndexType::IvfHnswFlat.version(),
                    source_dataset_version,
                    vec![],
                )],
            )
            .await
            .unwrap();

        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].uuid, uuid);
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
        assert_eq!(indices[0].dataset_version, source_dataset_version);

        let err = dataset
            .commit_existing_index_segments(
                "future_vector_idx",
                "vector",
                vec![IndexSegment::new(
                    Uuid::new_v4(),
                    dataset.fragment_bitmap().as_ref().clone(),
                    [dataset.schema().field("vector").unwrap().id],
                    Arc::new(vector_index_details(&params, None)),
                    IndexType::IvfHnswFlat.version(),
                    dataset.manifest.version + 1,
                    vec![],
                )],
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("future dataset version"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_create_index_vector_commits_with_segment_metadata() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(128),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        let params = VectorIndexParams::with_ivf_flat_params(
            DistanceType::L2,
            prepare_vector_ivf(&dataset, "vector").await,
        );

        let committed = dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, false)
            .await
            .unwrap();

        assert!(
            committed
                .files
                .as_ref()
                .is_some_and(|files| !files.is_empty()),
            "single-machine vector create_index should preserve committed file info"
        );

        let loaded = dataset.load_indices_by_name(&committed.name).await.unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].uuid, committed.uuid);
        assert!(
            loaded[0]
                .files
                .as_ref()
                .is_some_and(|files| !files.is_empty()),
            "committed metadata loaded from the manifest should include file info"
        );
    }

    /// Without stable row ids a row id and a row address are the same number,
    /// so a fresh build keeps its subtype's pre-migration version and stays
    /// readable by releases that predate `VECTOR_ROW_ADDR_DOMAIN_VERSION`.
    /// With stable row ids the two differ: the segment stays in the row-id
    /// domain unless the dataset opts in to the row-address domain, and the
    /// version must say which it stores.
    #[rstest]
    #[case::ivf_rq(IndexType::IvfRq)]
    #[case::ivf_hnsw_rq(IndexType::IvfHnswRq)]
    #[tokio::test]
    async fn test_create_index_ivf_rq_preserves_index_version(
        #[case] index_type: IndexType,
        #[values(false, true)] enable_stable_row_ids: bool,
        #[values(false, true)] row_addr_domain: bool,
    ) {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let reader = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(128),
                lance_datagen::BatchCount::from(2),
            );
        let mut dataset = Dataset::write(
            reader,
            &dataset_uri,
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        if row_addr_domain {
            dataset
                .update_config([(
                    crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
                    "true",
                )])
                .await
                .unwrap();
        }

        let params = match index_type {
            IndexType::IvfHnswRq => VectorIndexParams::with_ivf_hnsw_rq_params(
                DistanceType::L2,
                IvfBuildParams::new(4),
                HnswBuildParams::default(),
                RQBuildParams::new(1),
            ),
            _ => VectorIndexParams::ivf_rq(4, 1, DistanceType::L2),
        };

        let committed = dataset
            .create_index(&["vector"], index_type, None, &params, false)
            .await
            .unwrap();

        let stores_row_addrs = enable_stable_row_ids && row_addr_domain;
        let expected = if stores_row_addrs {
            index_type.version()
        } else {
            index_type.row_id_domain_version()
        };
        assert_ne!(
            index_type.version(),
            index_type.row_id_domain_version(),
            "the two versions must differ or this asserts nothing"
        );
        assert_eq!(committed.index_version, expected);
        assert_eq!(
            committed.results_are_row_addrs(),
            stores_row_addrs,
            "the version is what tells a reader which domain the segment stores"
        );

        let loaded = dataset.load_indices_by_name(&committed.name).await.unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].index_version, expected);
    }

    #[tokio::test]
    async fn test_optimize_should_not_removes_delta_indices() {
        let tmpdir = TempStrDir::default();
        let dataset_uri = format!("file://{}", tmpdir.as_str());

        let num_rows = 256;
        let reader = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(num_rows),
                lance_datagen::BatchCount::from(1),
            );

        let mut dataset = Dataset::write(reader, &dataset_uri, None).await.unwrap();

        let vector_params = VectorIndexParams::ivf_pq(1, 8, 1, MetricType::L2, 50);
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None, // Will auto-generate name "vector_idx"
                &vector_params,
                false,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1, "Should have 1 index");
        assert_eq!(indices[0].name, "vector_idx");
        assert_eq!(indices[0].fragment_bitmap.as_ref().unwrap().len(), 1);
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().contains(0));

        // create again with replace=false
        let res = dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None, // Will auto-generate name "vector_idx"
                &vector_params,
                false,
            )
            .await;
        assert!(res.is_err());

        // create again with replace=true
        dataset
            .create_index(
                &["vector"],
                IndexType::Vector,
                None, // Will auto-generate name "vector_idx"
                &vector_params,
                true,
            )
            .await
            .unwrap();
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1, "Should have 1 index");
        assert_eq!(indices[0].name, "vector_idx");
        assert_eq!(indices[0].fragment_bitmap.as_ref().unwrap().len(), 1);
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().contains(0));

        let scalar_params =
            ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::BTree);
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None, // Will auto-generate name "id_idx"
                &scalar_params,
                false,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 2, "Should have 2 indices");

        let num_new_rows = 32;
        let new_reader = lance_datagen::gen_batch()
            .col(
                "id",
                lance_datagen::array::step_custom::<Int32Type>(num_rows as i32, 1),
            )
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(16)),
            )
            .into_reader_rows(
                lance_datagen::RowCount::from(num_new_rows),
                lance_datagen::BatchCount::from(1),
            );

        dataset = Dataset::write(
            new_reader,
            &dataset_uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Load indices before optimization
        let indices_before = dataset.load_indices().await.unwrap();
        assert_eq!(indices_before.len(), 2, "Should still have 2 indices");

        // Optimize with num_indices_to_merge=0
        let optimize_options = OptimizeOptions::append();
        dataset.optimize_indices(&optimize_options).await.unwrap();

        // Load indices after optimization
        let indices_after = dataset.load_indices().await.unwrap();

        // After unifying scalar optimize, `OptimizeOptions::append()` honors
        // `Some(0)` for BTree the same way it does for vector: keep the old
        // segment, add a delta for the unindexed fragment. So we now expect:
        //   1. id_idx old segment, bitmap [0]
        //   2. id_idx delta segment, bitmap [1]
        //   3. vector_idx old segment, bitmap [0]
        //   4. vector_idx delta segment, bitmap [1]
        // Previously BTree silently merged into 1 segment because legacy
        // scalar ignored `num_indices_to_merge`.
        assert_eq!(indices_after.len(), 4, "{:?}", indices_after);
        let id_indices = indices_after
            .iter()
            .filter(|idx| idx.name == "id_idx")
            .collect::<Vec<_>>();
        let vector_indices = indices_after
            .iter()
            .filter(|idx| idx.name == "vector_idx")
            .collect::<Vec<_>>();
        for indices in [&id_indices, &vector_indices] {
            assert_eq!(indices.len(), 2);
            assert!(
                indices
                    .iter()
                    .any(|idx| idx.fragment_bitmap.as_ref().unwrap().contains(0)
                        && idx.fragment_bitmap.as_ref().unwrap().len() == 1)
            );
            assert!(
                indices
                    .iter()
                    .any(|idx| idx.fragment_bitmap.as_ref().unwrap().contains(1)
                        && idx.fragment_bitmap.as_ref().unwrap().len() == 1)
            );
        }
    }

    #[tokio::test]
    async fn wp6_index_dir_guard_detects_existing_directories() {
        let (store, _) = Storage::from_uri("memory://").await.unwrap();
        let dir = Path::from("_indices/existing");
        assert!(!index_dir_has_objects(store.as_ref(), &dir).await.unwrap());
        let file = dir.clone().join("index.idx");
        store
            .put(&file, &bytes::Bytes::from_static(b"x"))
            .await
            .unwrap();
        assert!(index_dir_has_objects(store.as_ref(), &dir).await.unwrap());
    }

    /// Immediate UUID-named subdirectories of `dir`, i.e. one entry per
    /// index directory stored directly under a data-only base or `_indices`.
    fn uuid_dirs(dir: &std::path::Path) -> BTreeSet<String> {
        std::fs::read_dir(dir)
            .map(|entries| {
                entries
                    .flatten()
                    .filter_map(|entry| {
                        let name = entry.file_name().to_string_lossy().into_owned();
                        (entry.path().is_dir() && Uuid::parse_str(&name).is_ok()).then_some(name)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A grouped (B layout) table whose `text`/`id`/`value` columns live in root
    /// groups and whose `base_text` column is a copy of `text` owned by group 1
    /// on the registered data-only base 1.
    async fn grouped_dataset_with_base_text(uri: &str, base_uri: &str) -> (Dataset, u32) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [1, 2, 3, 4]),
            ("text", Utf8, ["alpha", "beta", "gamma", "delta"]),
            ("value", Int32, [10, 20, 30, 40])
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone()), Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                column_groups: ColumnGroupMode::Fixed(1),
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let base = BasePath::new(0, format!("file://{base_uri}"), None, false);
        let mut dataset = Arc::new(dataset).add_bases(vec![base], None).await.unwrap();
        let base_id = dataset.manifest.base_paths.keys().next().copied().unwrap();
        dataset
            .add_columns_with_groups(
                NewColumnTransform::SqlExpressions(vec![("base_text".into(), "text".into())]),
                None,
                None,
                ColumnGroupSpec {
                    key: ColumnGroupKey {
                        name: "base_group".to_string(),
                        version: "v1".to_string(),
                    },
                    mode: ColumnGroupWriteMode::NewGeneration,
                    columns: vec!["base_text".to_string()],
                    base_id: Some(base_id),
                },
            )
            .await
            .unwrap();
        (dataset, base_id)
    }

    /// A failed base-local BTree build (`CreateIndexBuilder::base_id`, the same
    /// route `create_index_on_base` pins) reclaims the directory it minted on
    /// the base, leaves pre-existing base and root directories alone, and a
    /// retry commits normally.
    #[tokio::test]
    async fn test_failed_base_local_builder_reclaims_only_its_directory() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let uri = root.as_str();
        let base_path = std::path::Path::new(base.as_str());
        let (mut dataset, base_id) = grouped_dataset_with_base_text(uri, base.as_str()).await;
        let base_group = dataset
            .manifest
            .column_groups
            .iter()
            .find(|definition| definition.base_id == Some(base_id))
            .expect("fixture must own a group on the base")
            .group_id;

        // Pre-existing objects that a failed build must never touch: a sibling
        // file on the base, an existing UUID directory on the base (another
        // attempt), and an existing root index directory.
        let base_sentinel = base_path.join("other-worker.keep");
        std::fs::write(&base_sentinel, b"keep").unwrap();
        let existing_base_uuid = Uuid::new_v4();
        let existing_base_dir = base_path.join(existing_base_uuid.to_string());
        std::fs::create_dir_all(&existing_base_dir).unwrap();
        std::fs::write(existing_base_dir.join("index.idx"), b"keep").unwrap();
        let existing_root_uuid = Uuid::new_v4();
        let root_dir = std::path::Path::new(uri).join("_indices");
        std::fs::create_dir_all(root_dir.join(existing_root_uuid.to_string())).unwrap();
        std::fs::write(
            root_dir
                .join(existing_root_uuid.to_string())
                .join("index.idx"),
            b"keep",
        )
        .unwrap();
        let base_before = uuid_dirs(base_path);
        let root_before = index_dir_names(&dataset).await;

        let progress = Arc::new(FailAfterStage {
            stage: "write_btree_index",
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let error = dataset
            .create_index_builder(
                &["base_text"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .base_id(Some(base_id))
            .name("base_text_idx".into())
            .progress(progress)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert_eq!(
            uuid_dirs(base_path),
            base_before,
            "the failed base-local build must reclaim its minted base directory"
        );
        assert_eq!(
            index_dir_names(&dataset).await,
            root_before,
            "root index directories must be untouched by a base-local failure"
        );
        assert!(base_sentinel.exists());
        assert!(existing_base_dir.join("index.idx").exists());
        assert!(root_dir.join(existing_root_uuid.to_string()).exists());

        // A retry lands the index on the group's base, owned by the group.
        let index = dataset
            .create_index_builder(
                &["base_text"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .base_id(Some(base_id))
            .name("base_text_idx".into())
            .await
            .unwrap();
        assert_eq!(index.base_id, Some(base_id));
        assert_eq!(index.column_group_id, Some(base_group));
        let owned_dir = base_path.join(index.uuid.to_string());
        assert!(
            owned_dir.is_dir(),
            "the committed index files live on the base"
        );
        assert!(uuid_dirs(base_path).contains(&index.uuid.to_string()));
    }

    /// A commit that fails before publication (here the zero-timeout early
    /// exit) must still reclaim a base-minted index directory through its base
    /// store rather than leaving it for per-base GC or touching the root store.
    #[tokio::test]
    async fn test_early_commit_failure_reclaims_base_minted_index_directory() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let (dataset, base_id) = grouped_dataset_with_base_text(root.as_str(), base.as_str()).await;
        let index_id = Uuid::new_v4();
        let base_dir = dataset
            .index_dir_for_base(Some(base_id))
            .unwrap()
            .join(index_id.to_string());
        let base_store = dataset.storage(Some(base_id)).await.unwrap();
        let index_file = base_dir.clone().join("index.idx");
        base_store.put(&index_file, b"minted").await.unwrap();
        // A same-key decoy on the root store must never be touched.
        let root_store = dataset.table_state.storage.clone();
        let root_decoy = dataset
            .index_dir_for_base(None)
            .unwrap()
            .join(index_id.to_string())
            .join("index.idx");
        root_store.put(&root_decoy, b"root decoy").await.unwrap();

        let artifacts =
            CommitArtifacts::new().with_base_minted_index_dirs(vec![BaseArtifactPath::on_base(
                base_id,
                base_dir.clone(),
            )]);
        let transaction = TransactionBuilder::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: Vec::new(),
                removed_indices: Vec::new(),
            },
        )
        .build();
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_timeout(Some(std::time::Duration::ZERO))
            .with_artifacts(artifacts)
            .execute(transaction)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("timeout must be non-zero"),
            "{error}"
        );
        assert!(
            !base_store.exists(&index_file).await.unwrap(),
            "base-minted index directory must be reclaimed through the base store"
        );
        assert!(
            root_store.exists(&root_decoy).await.unwrap(),
            "the root store's same-key decoy must survive a base-scoped reclaim"
        );
    }

    /// A failed `execute_uncommitted` build pinned to a base reclaims its
    /// minted base directory and never touches the root store.
    #[tokio::test]
    async fn test_failed_base_local_execute_uncommitted_reclaims_base_directory() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let uri = root.as_str();
        let base_path = std::path::Path::new(base.as_str());
        let dataset = Dataset::write(
            gen_batch()
                .col("id", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(4.into(), 1.into()),
            uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        let base_registration = BasePath::new(0, format!("file://{}", base.as_str()), None, false);
        let mut dataset = Arc::new(dataset)
            .add_bases(vec![base_registration], None)
            .await
            .unwrap();
        let base_id = dataset.manifest.base_paths.keys().next().copied().unwrap();
        let base_sentinel = base_path.join("other-worker.keep");
        std::fs::write(&base_sentinel, b"keep").unwrap();
        let root_before = index_dir_names(&dataset).await;

        let progress = Arc::new(FailAfterStage {
            stage: "write_btree_index",
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let params = ScalarIndexParams::default();
        let mut builder = dataset
            .create_index_builder(&["id"], IndexType::BTree, &params)
            .base_id(Some(base_id))
            .name("id_idx".into())
            .progress(progress);
        let error = builder.execute_uncommitted().await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert!(
            uuid_dirs(base_path).is_empty(),
            "the failed uncommitted base-local build must reclaim its minted base directory"
        );
        assert!(base_sentinel.exists());
        assert_eq!(index_dir_names(&dataset).await, root_before);
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }

    /// `IndexSegmentBuilder` pinned to a base (as a remap/merge caller would
    /// set it up) reclaims its minted directory on the base when the build
    /// fails after writing files.
    #[tokio::test]
    async fn test_failed_base_local_index_segment_builder_reclaims_base_directory() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let uri = root.as_str();
        let base_path = std::path::Path::new(base.as_str());
        let dataset = Dataset::write(
            gen_batch()
                .col("id", lance_datagen::array::step::<Int32Type>())
                .into_reader_rows(4.into(), 1.into()),
            uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        let base_registration = BasePath::new(0, format!("file://{}", base.as_str()), None, false);
        let mut dataset = Arc::new(dataset)
            .add_bases(vec![base_registration], None)
            .await
            .unwrap();
        let base_id = dataset.manifest.base_paths.keys().next().copied().unwrap();
        let store = dataset.storage(Some(base_id)).await.unwrap();
        let dir = dataset.index_dir_for_base(Some(base_id)).unwrap();
        dataset.index_write_target = Some((base_id, store, dir));
        let base_sentinel = base_path.join("other-worker.keep");
        std::fs::write(&base_sentinel, b"keep").unwrap();
        let root_before = index_dir_names(&dataset).await;

        let progress = Arc::new(FailAfterStage {
            stage: "write_btree_index",
            skip: 0,
            completed: AtomicUsize::new(0),
        });
        let error = IndexSegmentBuilder::new(
            &dataset,
            &["id"],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name_hint("id_idx".into())
        .progress(progress)
        .execute()
        .await
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert!(
            uuid_dirs(base_path).is_empty(),
            "the failed base-local segment build must reclaim its minted base directory"
        );
        assert!(base_sentinel.exists());
        assert_eq!(index_dir_names(&dataset).await, root_before);
    }

    /// A multi-segment FM build on a base reclaims every segment directory it
    /// minted before the failing segment, leaves the base's existing
    /// directories alone, and a retry commits the column-group layout index
    /// with per-segment file lists, digests, ownership and base placement.
    #[tokio::test]
    async fn test_failed_base_local_multi_segment_fmindex_reclaims_segment_directories() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let uri = root.as_str();
        let base_path = std::path::Path::new(base.as_str());
        let (mut dataset, base_id) = grouped_dataset_with_base_text(uri, base.as_str()).await;
        let existing_base_uuid = Uuid::new_v4();
        let existing_base_dir = base_path.join(existing_base_uuid.to_string());
        std::fs::create_dir_all(&existing_base_dir).unwrap();
        std::fs::write(existing_base_dir.join("index.idx"), b"keep").unwrap();
        let base_before = uuid_dirs(base_path);
        let root_before = index_dir_names(&dataset).await;

        let params = ScalarIndexParams::new("fm".into())
            .with_params(&serde_json::json!({"num_segments": 2}));
        let progress = Arc::new(FailAfterStage {
            stage: "build_fmindex_partitions",
            skip: 1,
            completed: AtomicUsize::new(0),
        });
        let error = dataset
            .create_index_builder(&["base_text"], IndexType::Fm, &params)
            .base_id(Some(base_id))
            .name("base_text_fm".into())
            .progress(progress.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("injected failure after index write"),
            "{error}"
        );
        assert_eq!(
            progress.completed.load(Ordering::SeqCst),
            2,
            "the first segment dir must have been written before the second failed"
        );
        assert_eq!(
            uuid_dirs(base_path),
            base_before,
            "the failed multi-segment build must reclaim every segment directory it minted"
        );
        assert_eq!(index_dir_names(&dataset).await, root_before);
        assert!(existing_base_dir.join("index.idx").exists());
        assert!(
            dataset.load_indices().await.unwrap().is_empty(),
            "the failed build must not commit any index"
        );

        // A retry commits on the column-group layout: each segment lists the
        // files written on the base and pins its owner, base and content digest.
        let base_group = dataset
            .manifest
            .column_groups
            .iter()
            .find(|definition| definition.base_id == Some(base_id))
            .expect("fixture must own a group on the base")
            .group_id;
        let created = dataset
            .create_index_builder(&["base_text"], IndexType::Fm, &params)
            .base_id(Some(base_id))
            .name("base_text_fm".into())
            .await
            .unwrap();
        assert_eq!(created.base_id, Some(base_id));
        assert_eq!(created.column_group_id, Some(base_group));
        assert!(created.content_digest.is_some());
        let segments = dataset.load_indices_by_name("base_text_fm").await.unwrap();
        assert_eq!(
            segments.len(),
            2,
            "multi-segment FM must commit two segments"
        );
        for segment in &segments {
            assert_eq!(segment.base_id, Some(base_id));
            assert_eq!(segment.column_group_id, Some(base_group));
            let files = segment
                .files
                .as_deref()
                .expect("a column-group layout segment persists its files");
            assert!(!files.is_empty());
            for file in files {
                assert_eq!(
                    file.digest.as_ref().map(Vec::len),
                    Some(32),
                    "every new segment file must record a BLAKE3-256 digest"
                );
                assert!(
                    base_path
                        .join(segment.uuid.to_string())
                        .join(&file.path)
                        .is_file(),
                    "segment files must live on the base"
                );
            }
            let recorded = segment
                .content_digest
                .as_deref()
                .expect("a column-group layout segment records content_digest");
            assert_eq!(
                recorded,
                content_digest_of(files).unwrap().as_slice(),
                "content_digest must match the recorded file list"
            );
            assert!(
                !std::path::Path::new(uri)
                    .join("_indices")
                    .join(segment.uuid.to_string())
                    .exists(),
                "base-local segment files must not also be written at the root"
            );
        }
        // The committed FM index answers queries from its base-local files.
        let mut scan = dataset.scan();
        scan.filter("contains(base_text, 'alpha')").unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(
            plan.contains("ScalarIndexQuery") && plan.contains("Fm"),
            "expected the FM index in the query plan, got:\n{plan}"
        );
        let result = scan.try_into_batch().await.unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 1]);
    }

    /// A base-local CreateIndex that loses a concurrent commit race reclaims
    /// the base directory it minted, while the winner's directory on the same
    /// base survives.
    #[tokio::test]
    async fn test_concurrent_base_local_create_index_reclaims_loser_directory() {
        let root = TempStrDir::default();
        let base = TempStrDir::default();
        let uri = root.as_str();
        let base_path = std::path::Path::new(base.as_str());
        let (dataset, base_id) = grouped_dataset_with_base_text(uri, base.as_str()).await;
        let read_version = dataset.manifest.version;
        let mut winner = dataset.checkout_version(read_version).await.unwrap();
        let mut loser = dataset.checkout_version(read_version).await.unwrap();

        let params = ScalarIndexParams::default();
        let first = winner
            .create_index_on_base(
                &["base_text"],
                IndexType::BTree,
                Some("base_text_idx".into()),
                &params,
                false,
                base_id,
            )
            .await
            .unwrap();
        let dirs_before = uuid_dirs(base_path);
        assert_eq!(dirs_before.len(), 1);
        assert!(dirs_before.contains(&first.uuid.to_string()));

        let second = loser
            .create_index_on_base(
                &["base_text"],
                IndexType::BTree,
                Some("base_text_idx".into()),
                &params,
                false,
                base_id,
            )
            .await;
        assert!(
            matches!(second, Err(Error::RetryableCommitConflict { .. })),
            "second concurrent base-local create_index should be retryable, got {second:?}"
        );
        assert_eq!(
            uuid_dirs(base_path),
            dirs_before,
            "the rejected base-local CreateIndex must reclaim its minted directory and keep the winner's"
        );
        let committed = winner.load_indices_by_name("base_text_idx").await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].uuid, first.uuid);
        assert_eq!(committed[0].base_id, Some(base_id));
    }

    #[tokio::test]
    async fn wp6_minted_uuid_never_reuses_an_existing_index_directory() {
        let mut dataset = gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(8))
            .await
            .unwrap();
        let existing = dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let minted = mint_fresh_index_uuid(&dataset).await.unwrap();
        assert_ne!(minted, existing.uuid);
        let (store, minted_dir) = dataset.new_index_location(minted);
        assert!(
            !index_dir_has_objects(store.as_ref(), &minted_dir)
                .await
                .unwrap()
        );
        let (store, existing_dir) = dataset.new_index_location(existing.uuid);
        assert!(
            index_dir_has_objects(store.as_ref(), &existing_dir)
                .await
                .unwrap()
        );
    }
}
