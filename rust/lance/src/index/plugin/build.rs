// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Runs a plugin's build, one stage at a time and on as many machines as the
//! caller likes.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};
use lance_arrow::RecordBatchExt;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
use lance_index_api::{
    BatchStream, BuildIndex, BuildJob, Finished, InputSpec, Order, ROW, Result as PluginResult,
    Rows, SegmentMeta, SegmentReader, SegmentWriter, Split, Stage, Task, TaskInput, VALUE, Writes,
};
use lance_table::format::{IndexFile, index_details_are_row_addrs};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::files::{DatasetFiles, FileRecorder};
use super::{IndexPluginRegistry, host_error, plugin_error};
use crate::Dataset;
use crate::index::scalar::{TrainingScanOptions, load_training_data};
use crate::index::{DatasetIndexExt, IndexSegment};

/// An index build that the caller drives.
///
/// This is plain data. A coordinator can store it, restart and carry on, and
/// each [`BuildTask`] can go to another machine.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::index::plugin::build::{StagedBuild, run_task};
/// # async fn example(dataset: &mut Dataset) -> Result<()> {
/// let mut build = StagedBuild::try_new(dataset, "BTree", "id", "{}").await?;
/// loop {
///     let tasks = build.next_tasks(dataset)?;
///     if tasks.is_empty() {
///         break;
///     }
///     let mut outputs = Vec::new();
///     for task in &tasks {
///         // Any machine can run this, given the dataset and the task.
///         outputs.push(run_task(dataset, task).await?);
///     }
///     build.finish_stage(dataset, outputs)?;
/// }
/// build.commit(dataset, "id_idx").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagedBuild {
    dataset_version: u64,
    column: String,
    fragments: Vec<u32>,
    fragments_per_task: usize,
    row_addresses: bool,
    plugin: String,
    job: BuildJob,
    /// The attempts whose output counts, by stage and task number.
    shared: Vec<SharedStage>,
    segments: Vec<TaskOutput>,
}

/// The output of a stage that later stages read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SharedStage {
    stage: String,
    attempts: Vec<Uuid>,
}

/// One unit of work, with everything a worker needs besides the dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildTask {
    dataset_version: u64,
    column: String,
    fragments: Vec<u32>,
    row_addresses: bool,
    shared: Vec<SharedStage>,
    task: Task,
}

impl BuildTask {
    /// The stage this task belongs to.
    pub fn stage(&self) -> &str {
        &self.task.stage.name
    }

    /// The fragments this task reads, or none if it reads only shared files.
    pub fn fragments(&self) -> &[u32] {
        &self.fragments
    }
}

/// What a task produced.
///
/// Every attempt writes to a directory of its own, so running a task twice is
/// harmless: the caller passes on one output, and the other directory is an
/// unreferenced index that [`Dataset::cleanup_old_versions`] removes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskOutput {
    attempt: Uuid,
    stage: String,
    number: u32,
    fragments: Vec<u32>,
    segment: Option<SegmentMeta>,
    /// Name and size of each file.
    files: Vec<(String, u64)>,
}

fn build_plugin<'a>(
    registry: Option<&'a Arc<IndexPluginRegistry>>,
    name: &str,
) -> Result<&'a dyn BuildIndex> {
    let plugin = registry
        .and_then(|registry| registry.get_by_name(name))
        .ok_or_else(|| {
            Error::invalid_input(format!("no index plugin named '{name}' in this session"))
        })?;
    plugin
        .as_build()
        .ok_or_else(|| Error::not_supported(format!("index plugin '{name}' cannot build indices")))
}

impl StagedBuild {
    /// Plan a build of `column` over the dataset's current fragments, by a plugin
    /// of the dataset's session. `params` is the plugin's own JSON.
    pub async fn try_new(
        dataset: &Dataset,
        plugin: &str,
        column: &str,
        params: &str,
    ) -> Result<Self> {
        let registry = dataset.session.index_plugins();
        build_plugin(registry, plugin)?;
        let descriptor = registry
            .and_then(|registry| registry.get_by_name(plugin))
            .map(|plugin| plugin.descriptor());
        let format = descriptor
            .and_then(|descriptor| descriptor.formats.into_iter().next())
            .ok_or_else(|| {
                Error::invalid_input(format!("index plugin '{plugin}' declares no format"))
            })?;
        let details = prost_types::Any {
            type_url: format.type_url,
            value: vec![],
        };
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::field_not_found(column, dataset.schema().field_paths()))?;
        let fragments = dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect::<Vec<_>>();
        Ok(Self {
            dataset_version: dataset.manifest.version,
            column: column.to_string(),
            fragments,
            fragments_per_task: usize::MAX,
            row_addresses: index_details_are_row_addrs(
                &details,
                i32::try_from(format.write_version).map_err(|error| {
                    Error::invalid_input(format!(
                        "index plugin '{plugin}' writes version {}: {error}",
                        format.write_version
                    ))
                })?,
            ),
            plugin: plugin.to_string(),
            job: BuildJob {
                params: params.to_string(),
                field: arrow_schema::Field::from(field),
                rows: dataset.count_rows(None).await? as u64,
            },
            shared: vec![],
            segments: vec![],
        })
    }

    /// Divide stages that split by rows into tasks of at most this many
    /// fragments. The default is one task.
    pub fn with_fragments_per_task(mut self, fragments: usize) -> Result<Self> {
        if fragments == 0 {
            return Err(Error::invalid_input(
                "fragments_per_task must be at least 1, got 0",
            ));
        }
        self.fragments_per_task = fragments;
        Ok(self)
    }

    /// Use these files as the output of `stage` instead of running it, for
    /// example to share one set of centroids between builds.
    pub async fn supply_stage(
        &mut self,
        dataset: &Dataset,
        stage: &str,
        files: impl IntoIterator<Item = (String, Bytes)>,
    ) -> Result<()> {
        let next = self.next_stage(dataset)?;
        let expected = next.as_ref().map(|stage| stage.name.as_str());
        if expected != Some(stage) {
            return Err(Error::invalid_input(format!(
                "cannot supply stage '{stage}': the build's next stage is {expected:?}"
            )));
        }
        let attempt = Uuid::new_v4();
        let recorder = FileRecorder::new(
            dataset.table_state.storage.clone(),
            dataset.indices_dir().join(attempt.to_string()),
        );
        for (name, bytes) in files {
            let mut file = recorder.create(&name).await.map_err(plugin_error)?;
            file.append(bytes).await.map_err(plugin_error)?;
            file.finish().await.map_err(plugin_error)?;
        }
        self.shared.push(SharedStage {
            stage: stage.to_string(),
            attempts: vec![attempt],
        });
        Ok(())
    }

    /// Read back a finished stage's files, to supply them to another build.
    pub async fn stage_file(
        &self,
        dataset: &Dataset,
        stage: &str,
        number: u32,
        file: &str,
    ) -> Result<Bytes> {
        let files = StageFiles::new(dataset, &self.shared);
        let name = format!("{stage}/{number}/{file}");
        let size = files.size(&name).await.map_err(plugin_error)?;
        let bytes = files
            .read(&name, std::slice::from_ref(&(0..size)))
            .await
            .map_err(plugin_error)?;
        Ok(bytes.into_iter().next().unwrap_or_default())
    }

    fn done(&self) -> Vec<Finished> {
        let shared = self.shared.iter().map(|stage| Finished {
            stage: stage.stage.clone(),
            tasks: stage.attempts.len() as u32,
        });
        let segments = self.segments.first().map(|output| Finished {
            stage: output.stage.clone(),
            tasks: self.segments.len() as u32,
        });
        shared.chain(segments).collect()
    }

    fn next_stage(&self, dataset: &Dataset) -> Result<Option<Stage>> {
        let plugin = build_plugin(dataset.session.index_plugins(), &self.plugin)?;
        let stage = plugin
            .next_stage(&self.job, &self.done())
            .map_err(plugin_error)?;
        if let Some(stage) = &stage {
            if stage.writes == Writes::Segment && !self.segments.is_empty() {
                return Err(Error::not_supported(format!(
                    "index plugin '{}' writes segments in two stages",
                    self.plugin
                )));
            }
            // Lance has to know which rows a segment covers. A plugin that splits
            // the work another way does so in a shared stage, then writes the
            // segment in one task.
            if stage.writes == Writes::Segment && matches!(stage.split, Split::Tasks(_)) {
                return Err(Error::not_supported(format!(
                    "index plugin '{}' writes segments in tasks that do not cover rows",
                    self.plugin
                )));
            }
        }
        Ok(stage)
    }

    /// The tasks of the next stage, or none when the build is ready to commit.
    pub fn next_tasks(&self, dataset: &Dataset) -> Result<Vec<BuildTask>> {
        let Some(stage) = self.next_stage(dataset)? else {
            return Ok(vec![]);
        };
        let shares: Vec<&[u32]> = match stage.split {
            Split::Once => vec![&self.fragments],
            Split::ByRows => self
                .fragments
                .chunks(self.fragments_per_task.min(self.fragments.len()).max(1))
                .collect(),
            Split::Tasks(tasks) => vec![&[]; tasks as usize],
        };
        let plugin = dataset
            .session
            .index_plugins()
            .and_then(|registry| registry.get_by_name(&self.plugin));
        let plugin_version = plugin
            .map(|plugin| plugin.descriptor().plugin_version)
            .unwrap_or_default();
        Ok(shares
            .into_iter()
            .enumerate()
            .map(|(number, fragments)| BuildTask {
                dataset_version: self.dataset_version,
                column: self.column.clone(),
                fragments: fragments.to_vec(),
                row_addresses: self.row_addresses,
                shared: self.shared.clone(),
                task: Task {
                    plugin: self.plugin.clone(),
                    plugin_version: plugin_version.clone(),
                    job: self.job.clone(),
                    done: self.done(),
                    stage: stage.clone(),
                    number: number as u32,
                },
            })
            .collect())
    }

    /// Record the output of every task of the current stage.
    pub fn finish_stage(&mut self, dataset: &Dataset, mut outputs: Vec<TaskOutput>) -> Result<()> {
        let tasks = self.next_tasks(dataset)?;
        outputs.sort_by_key(|output| output.number);
        let expected = tasks.iter().map(|task| (task.stage(), task.task.number));
        let actual = outputs
            .iter()
            .map(|output| (output.stage.as_str(), output.number));
        if tasks.is_empty() || !expected.clone().eq(actual.clone()) {
            return Err(Error::invalid_input(format!(
                "a stage needs one output from each task: expected {:?}, got {:?}",
                expected.collect::<Vec<_>>(),
                actual.collect::<Vec<_>>()
            )));
        }
        match tasks[0].task.stage.writes {
            Writes::Segment => self.segments = outputs,
            Writes::Shared => self.shared.push(SharedStage {
                stage: tasks[0].stage().to_string(),
                attempts: outputs.iter().map(|output| output.attempt).collect(),
            }),
        }
        Ok(())
    }

    /// Run whatever is left of the build on this machine.
    pub async fn run(&mut self, dataset: &Dataset, concurrency: usize) -> Result<()> {
        loop {
            let tasks = self.next_tasks(dataset)?;
            if tasks.is_empty() {
                return Ok(());
            }
            let outputs = stream::iter(&tasks)
                .map(|task| run_task(dataset, task))
                .buffer_unordered(concurrency.max(1))
                .try_collect()
                .await?;
            self.finish_stage(dataset, outputs)?;
        }
    }

    /// Commit the segments as the index `name`, then delete the shared files.
    pub async fn commit(self, dataset: &mut Dataset, name: &str) -> Result<()> {
        if !self.next_tasks(dataset)?.is_empty() {
            return Err(Error::invalid_input(format!(
                "cannot commit index '{name}': its build has stages left to run"
            )));
        }
        let field = dataset
            .schema()
            .field(&self.column)
            .ok_or_else(|| Error::field_not_found(&self.column, dataset.schema().field_paths()))?
            .id;
        let segments = self
            .segments
            .into_iter()
            .map(|output| {
                let meta = output.segment.ok_or_else(|| {
                    Error::internal(format!("task {} wrote no segment", output.number))
                })?;
                Ok(IndexSegment::new(
                    output.attempt,
                    output.fragments.iter().copied().collect::<RoaringBitmap>(),
                    [field],
                    Arc::new(prost_types::Any {
                        type_url: meta.type_url,
                        value: meta.details.to_vec(),
                    }),
                    meta.version as i32,
                    self.dataset_version,
                    [],
                )
                .with_files(
                    output
                        .files
                        .into_iter()
                        .map(|(path, size_bytes)| IndexFile {
                            path,
                            size_bytes,
                            file_metadata_size_bytes: None,
                        })
                        .collect(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        dataset
            .commit_existing_index_segments(name, &self.column, segments)
            .await?;
        for attempt in self.shared.iter().flat_map(|stage| &stage.attempts) {
            let dir = dataset.indices_dir().join(attempt.to_string());
            // The index is committed, and cleanup would find these files anyway.
            if let Err(error) = dataset.table_state.storage.remove_dir_all(dir).await {
                log::warn!("Could not delete files shared by the build of '{name}': {error}");
            }
        }
        Ok(())
    }
}

/// Run one task. The session of `dataset` must have the same version of the
/// plugin as the coordinator's.
pub async fn run_task(dataset: &Dataset, task: &BuildTask) -> Result<TaskOutput> {
    let registry = dataset.session.index_plugins();
    let plugin = build_plugin(registry, &task.task.plugin)?;
    let version = registry
        .and_then(|registry| registry.get_by_name(&task.task.plugin))
        .map(|plugin| plugin.descriptor().plugin_version);
    if version.as_ref() != Some(&task.task.plugin_version) {
        return Err(Error::invalid_input(format!(
            "this task is for version {} of index plugin '{}', but this session has {version:?}",
            task.task.plugin_version, task.task.plugin
        )));
    }
    let snapshot;
    let dataset = if dataset.manifest.version == task.dataset_version {
        dataset
    } else {
        snapshot = dataset.checkout_version(task.dataset_version).await?;
        &snapshot
    };
    let attempt = Uuid::new_v4();
    let output = Arc::new(FileRecorder::new(
        dataset.table_state.storage.clone(),
        dataset.indices_dir().join(attempt.to_string()),
    ));
    let input = TaskInput {
        rows: match &task.task.stage.rows {
            Some(spec) => Some(read_rows(dataset, task, spec).await?),
            None => None,
        },
        files: Arc::new(StageFiles::new(dataset, &task.shared)),
    };
    let segment = plugin
        .run_task(&task.task, input, output.clone())
        .await
        .map_err(plugin_error)?;
    if segment.is_some() != (task.task.stage.writes == Writes::Segment) {
        return Err(Error::internal(format!(
            "stage '{}' of index plugin '{}' writes {:?}, but its task returned {segment:?}",
            task.stage(),
            task.task.plugin,
            task.task.stage.writes
        )));
    }
    if let Some(segment) = &segment {
        let details = prost_types::Any {
            type_url: segment.type_url.clone(),
            value: segment.details.to_vec(),
        };
        if index_details_are_row_addrs(&details, segment.version as i32) != task.row_addresses {
            return Err(Error::internal(format!(
                "index plugin '{}' wrote version {} of {}, whose rows are identified another way \
                 than in the version it declares to write",
                task.task.plugin, segment.version, segment.type_url
            )));
        }
    }
    Ok(TaskOutput {
        attempt,
        stage: task.task.stage.name.clone(),
        number: task.task.number,
        fragments: task.fragments.clone(),
        segment,
        files: output
            .take_files()?
            .into_iter()
            .map(|file| (file.path, file.size_bytes))
            .collect(),
    })
}

async fn read_rows(dataset: &Dataset, task: &BuildTask, spec: &InputSpec) -> Result<BatchStream> {
    if let Rows::Sample(rows) = spec.rows {
        let projection = dataset.schema().project(&[task.column.as_str()])?;
        let batch = dataset
            .sample(rows, &projection, Some(&task.fragments))
            .await?;
        let values = batch
            .column_by_qualified_name(&task.column)
            .ok_or_else(|| {
                Error::internal(format!("the sample has no column '{}'", task.column))
            })?;
        let batch =
            arrow_array::RecordBatch::try_from_iter_with_nullable([(VALUE, values.clone(), true)])?;
        return Ok(stream::once(std::future::ready(Ok(batch))).boxed());
    }
    let criteria = TrainingCriteria::new(match spec.order {
        Order::Any => TrainingOrdering::None,
        Order::Value => TrainingOrdering::Values,
        Order::Row => TrainingOrdering::Addresses,
    });
    let criteria = if task.row_addresses {
        criteria.with_row_addr()
    } else {
        criteria.with_row_id()
    };
    let rows = load_training_data(
        dataset,
        &task.column,
        &criteria,
        None,
        true,
        Some(task.fragments.clone()),
        TrainingScanOptions::default(),
    )
    .await?;
    let schema = rows.schema();
    let fields = schema
        .fields()
        .iter()
        .zip([VALUE, ROW])
        .map(|(field, name)| field.as_ref().clone().with_name(name))
        .collect::<Vec<_>>();
    let schema = Arc::new(arrow_schema::Schema::new(fields));
    let first = arrow_array::RecordBatch::new_empty(schema.clone());
    let rows = rows.map(move |batch| {
        let batch = batch.map_err(host_error)?;
        Ok(arrow_array::RecordBatch::try_new(
            schema.clone(),
            batch.columns().to_vec(),
        )?)
    });
    Ok(stream::once(std::future::ready(Ok(first)))
        .chain(rows)
        .boxed())
}

/// The output of finished stages, under the names the contract gives them.
struct StageFiles {
    files: DatasetFiles,
    stages: Vec<SharedStage>,
}

impl StageFiles {
    fn new(dataset: &Dataset, stages: &[SharedStage]) -> Self {
        Self {
            files: DatasetFiles::new(dataset.table_state.storage.clone(), dataset.indices_dir()),
            stages: stages.to_vec(),
        }
    }

    /// Turn `{stage}/{task number}/{file}` into `{attempt}/{file}`.
    fn locate(&self, name: &str) -> PluginResult<String> {
        let located = name.split_once('/').and_then(|(stage, rest)| {
            let (number, file) = rest.split_once('/')?;
            let stage = self.stages.iter().find(|output| output.stage == stage)?;
            let attempt = stage.attempts.get(number.parse::<usize>().ok()?)?;
            Some(format!("{attempt}/{file}"))
        });
        located.ok_or_else(|| lance_index_api::Error::NotFound(name.to_string()))
    }
}

#[async_trait]
impl SegmentReader for StageFiles {
    async fn size(&self, file: &str) -> PluginResult<u64> {
        self.files.size(&self.locate(file)?).await
    }

    async fn read(&self, file: &str, ranges: &[Range<u64>]) -> PluginResult<Vec<Bytes>> {
        self.files.read(&self.locate(file)?, ranges).await
    }
}
