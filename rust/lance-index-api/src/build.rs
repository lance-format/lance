// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::Field;
use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::{BatchStream, Result, SegmentMeta, SegmentReader};

/// The order in which a task wants its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Order {
    Any,
    /// Ascending, NULLs first.
    Value,
    /// Ascending row identity.
    Row,
}

/// Which rows a task wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rows {
    All,
    /// About this many, chosen by the host.
    Sample(usize),
}

/// The rows a stage reads: batches of ([`VALUE`](crate::VALUE), [`ROW`](crate::ROW)),
/// or of [`VALUE`](crate::VALUE) alone for a sample. NULL values are included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSpec {
    pub order: Order,
    pub rows: Rows,
}

/// One build. It never changes while the build runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildJob {
    /// The plugin's own parameters, as JSON.
    pub params: String,
    /// The indexed column.
    pub field: Field,
    /// How many rows the build covers.
    pub rows: u64,
}

/// How a stage divides into tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Split {
    /// One task sees every row the stage asks for.
    Once,
    /// The host divides the rows however it likes.
    ByRows,
    /// Exactly this many. Only the plugin knows what each number means.
    Tasks(u32),
}

/// What a stage leaves behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Writes {
    /// Files for later stages. The host deletes them when the build ends.
    Shared,
    /// Each task writes one finished segment.
    Segment,
}

/// One step of a build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage {
    pub name: String,
    pub split: Split,
    /// `None` if the stage reads only the files of earlier stages.
    pub rows: Option<InputSpec>,
    pub writes: Writes,
}

/// A stage whose output exists, whether this build ran it or the caller supplied it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finished {
    pub stage: String,
    pub tasks: u32,
}

/// Everything a worker needs besides rows and files. Plain data, so it can be
/// sent to another machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub plugin: String,
    /// The worker refuses the task if its own version differs.
    pub plugin_version: String,
    pub job: BuildJob,
    pub done: Vec<Finished>,
    pub stage: Stage,
    pub number: u32,
}

/// What a task reads.
pub struct TaskInput {
    /// Present if the stage asked for rows. Yields at least one batch, even if
    /// it is empty, so that the task can see the schema.
    pub rows: Option<BatchStream>,
    /// The output of earlier stages, as `{stage}/{task number}/{file}`.
    pub files: Arc<dyn SegmentReader>,
}

/// Where a task writes. Nothing is visible to later stages until the task succeeds.
#[async_trait]
pub trait SegmentWriter: Send + Sync {
    /// Start a file.
    async fn create(&self, file: &str) -> Result<Box<dyn FileWriter>>;
}

/// A file being written.
#[async_trait]
pub trait FileWriter: Send {
    async fn append(&mut self, data: Bytes) -> Result<()>;

    /// Publish the file. Dropping the writer without this discards it.
    async fn finish(&mut self) -> Result<()>;
}

/// The build half of a plugin.
#[async_trait]
pub trait BuildIndex: Send + Sync {
    /// What to run next given what exists, or `None` when the build is done.
    ///
    /// This depends only on its arguments, so a coordinator can restart, and
    /// a caller can supply a stage's files instead of running it.
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>>;

    /// Run one task, on any machine and maybe more than once. Returns the
    /// segment's metadata if the stage writes segments.
    async fn run_task(
        &self,
        task: &Task,
        input: TaskInput,
        output: Arc<dyn SegmentWriter>,
    ) -> Result<Option<SegmentMeta>>;
}
