// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Manifest-based namespace implementation
//!
//! This module provides a namespace implementation that uses a manifest table
//! to track tables and nested namespaces.

use super::DirectoryNamespace;
use super::manifest_feature_flags::{
    FLAG_ESCAPED_OBJECT_IDS, READER_FEATURE_FLAGS_KEY, WRITER_FEATURE_FLAGS_KEY, ensure_readable,
    ensure_writable, reader_flags, writer_flags,
};
use super::snapshot::SnapshotReader;
use arrow::array::builder::{ListBuilder, StringBuilder};
use arrow::array::{Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use bytes::Bytes;
use datafusion_common::DataFusionError;
use datafusion_physical_plan::{
    SendableRecordBatchStream,
    stream::RecordBatchStreamAdapter as DatafusionRecordBatchStreamAdapter,
};
use futures::{
    FutureExt, TryStreamExt,
    stream::{self, StreamExt},
};
use lance::dataset::index::LanceIndexStoreExt;
use lance::dataset::transaction::{Operation, Transaction};
use lance::dataset::{
    InsertBuilder, ReadParams, WhenMatched, WriteMode, WriteParams, builder::DatasetBuilder,
};
use lance::session::Session;
use lance::{Dataset, dataset::scanner::Scanner};
use lance_core::Error as LanceError;
use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY_POSITION;
use lance_core::{Error, ROW_ADDR, Result, box_error};
use lance_derive::async_trait;
use lance_index::progress::noop_progress;
use lance_index::registry::IndexPluginRegistry;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use lance_index::scalar::{
    BuiltinIndexType, CreatedIndex, ScalarIndexParams, index_files_to_table,
};
use lance_io::storage::{Error as StorageError, Path};
use lance_io::storage::{Storage, StorageParams, StorageRegistry};
use lance_io::stream::RecordBatchStream as LanceRecordBatchStream;
use lance_namespace::LanceNamespace;
use lance_namespace::error::NamespaceError;
use lance_namespace::models::{
    AlterTableAddColumnsRequest, AlterTableAddColumnsResponse, AlterTableAlterColumnsRequest,
    AlterTableAlterColumnsResponse, AlterTableDropColumnsRequest, AlterTableDropColumnsResponse,
    CreateNamespaceRequest, CreateNamespaceResponse, CreateTableRequest, CreateTableResponse,
    DeclareTableRequest, DeclareTableResponse, DeregisterTableRequest, DeregisterTableResponse,
    DescribeNamespaceRequest, DescribeNamespaceResponse, DescribeTableRequest,
    DescribeTableResponse, DropNamespaceRequest, DropNamespaceResponse, DropTableRequest,
    DropTableResponse, ListNamespacesRequest, ListNamespacesResponse, ListTablesRequest,
    ListTablesResponse, NamespaceExistsRequest, RegisterTableRequest, RegisterTableResponse,
    RenameTableRequest, RenameTableResponse, TableExistsRequest,
};
use lance_table::feature_flags::{apply_feature_flags, ensure_can_write_manifest};
use lance_table::format::{Fragment, IndexMetadata, Manifest};
use lance_table::io::commit::{CommitError, write_manifest_file_to_path};
use lance_table::transaction::validate_non_reusable_field_id_transition;
use roaring::RoaringBitmap;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
    ops::{Deref, DerefMut},
    sync::{Arc, LazyLock, Mutex as StdMutex, MutexGuard as StdMutexGuard},
};
use tokio::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use uuid::Uuid;

const MANIFEST_TABLE_NAME: &str = "__manifest";
const LANCE_DATA_DIR: &str = "data";
const LANCE_INDICES_DIR: &str = "_indices";
const DELIMITER: &str = "$";
/// Bounded concurrency for per-table `_versions/` probes when filtering declared tables.
/// Higher values reduce latency but increase burst load against the object store.
pub(crate) const DECLARED_FILTER_CONCURRENCY: usize = 16;

// Index names for the __manifest table
/// BTREE index on the object_id column for fast lookups
const OBJECT_ID_INDEX_NAME: &str = "object_id_btree";
/// Bitmap index on the object_type column for filtering by type
const OBJECT_TYPE_INDEX_NAME: &str = "object_type_bitmap";
/// LabelList index on the base_objects column for view dependencies
const BASE_OBJECTS_INDEX_NAME: &str = "base_objects_label_list";
/// Value field of the base_objects index, whose nested `List` type would
/// otherwise allocate an inner field per use.
static BASE_OBJECTS_VALUE_FIELD: LazyLock<Field> = LazyLock::new(|| {
    Field::new(
        VALUE_COLUMN_NAME,
        DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
        true,
    )
});
// Each retry reloads and rewrites the full manifest. Match the regular Lance
// commit retry budget so multi-process namespace writes can make progress.
const DEFAULT_MANIFEST_REWRITE_COMMIT_RETRIES: u32 = 20;
const MANIFEST_INDEX_BATCH_SIZE: usize = 8192;
// Dataset config keys of Lance's automatic old-version cleanup policy. Lance
// releases before 7.0 wrote this policy into every new dataset by default, so
// directory manifests created by those releases still carry it.
const AUTO_CLEANUP_CONFIG_PREFIX: &str = "lance.auto_cleanup.";

fn has_auto_cleanup_config(manifest: &Manifest) -> bool {
    manifest
        .config
        .keys()
        .any(|key| key.starts_with(AUTO_CLEANUP_CONFIG_PREFIX))
}

/// Object types that can be stored in the manifest
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectType {
    Namespace,
    Table,
}

impl ObjectType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Namespace => "namespace",
            Self::Table => "table",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "namespace" => Ok(Self::Namespace),
            "table" => Ok(Self::Table),
            _ => Err(NamespaceError::Internal {
                message: format!("Invalid object type: {}", s),
            }
            .into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CreateTableMode {
    Create,
    ExistOk,
    Overwrite,
}

impl CreateTableMode {
    pub(crate) fn parse(mode: Option<&str>) -> Result<Self> {
        match mode {
            None => Ok(Self::Create),
            Some(mode) if mode.eq_ignore_ascii_case("create") => Ok(Self::Create),
            Some(mode)
                if mode.eq_ignore_ascii_case("existok")
                    || mode.eq_ignore_ascii_case("exist_ok") =>
            {
                Ok(Self::ExistOk)
            }
            Some(mode) if mode.eq_ignore_ascii_case("overwrite") => Ok(Self::Overwrite),
            Some(mode) => Err(NamespaceError::InvalidInput {
                message: format!(
                    "Unsupported create_table mode '{}'. Supported modes are: 'Create', 'ExistOk', 'Overwrite'",
                    mode
                ),
            }
            .into()),
        }
    }

    pub(crate) fn write_mode(self) -> WriteMode {
        match self {
            Self::Overwrite => WriteMode::Overwrite,
            Self::Create | Self::ExistOk => WriteMode::Create,
        }
    }
}

/// `CreateNamespaceRequest.mode` from the Lance Namespace spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CreateNamespaceMode {
    Create,
    ExistOk,
    Overwrite,
}

impl CreateNamespaceMode {
    fn parse(mode: Option<&str>) -> Result<Self> {
        match mode {
            None => Ok(Self::Create),
            Some(mode) if mode.eq_ignore_ascii_case("create") => Ok(Self::Create),
            Some(mode)
                if mode.eq_ignore_ascii_case("existok")
                    || mode.eq_ignore_ascii_case("exist_ok") =>
            {
                Ok(Self::ExistOk)
            }
            Some(mode) if mode.eq_ignore_ascii_case("overwrite") => Ok(Self::Overwrite),
            Some(mode) => Err(NamespaceError::InvalidInput {
                message: format!(
                    "Unsupported create_namespace mode '{}'. Supported modes are: 'Create', 'ExistOk', 'Overwrite'",
                    mode
                ),
            }
            .into()),
        }
    }
}

/// `DropNamespaceRequest.mode` from the Lance Namespace spec: what to do when the
/// namespace to drop is not found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DropNamespaceMode {
    Fail,
    Skip,
}

impl DropNamespaceMode {
    fn parse(mode: Option<&str>) -> Result<Self> {
        match mode {
            None => Ok(Self::Fail),
            Some(mode) if mode.eq_ignore_ascii_case("fail") => Ok(Self::Fail),
            Some(mode) if mode.eq_ignore_ascii_case("skip") => Ok(Self::Skip),
            Some(mode) => Err(NamespaceError::InvalidInput {
                message: format!(
                    "Unsupported drop_namespace mode '{}'. Supported modes are: 'Fail', 'Skip'",
                    mode
                ),
            }
            .into()),
        }
    }
}

/// `DropNamespaceRequest.behavior` from the Lance Namespace spec: what to do when the
/// namespace to drop still has children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DropNamespaceBehavior {
    Restrict,
    Cascade,
}

impl DropNamespaceBehavior {
    fn parse(behavior: Option<&str>) -> Result<Self> {
        match behavior {
            None => Ok(Self::Restrict),
            Some(behavior) if behavior.eq_ignore_ascii_case("restrict") => Ok(Self::Restrict),
            Some(behavior) if behavior.eq_ignore_ascii_case("cascade") => Ok(Self::Cascade),
            Some(behavior) => Err(NamespaceError::InvalidInput {
                message: format!(
                    "Unsupported drop_namespace behavior '{}'. Supported behaviors are: 'Restrict', 'Cascade'",
                    behavior
                ),
            }
            .into()),
        }
    }
}

/// Information about a table stored in the manifest
#[derive(Debug, Clone)]
pub struct TableInfo {
    pub namespace: Vec<String>,
    pub name: String,
    pub location: String,
    pub metadata: Option<HashMap<String, String>>,
}

/// An entry to be inserted into the manifest table.
///
/// This struct makes the meaning of each field explicit, replacing the
/// previous tuple-based API `(String, ObjectType, Option<String>, Option<String>)`.
#[derive(Debug, Clone)]
pub struct ManifestEntry {
    /// The unique object identifier (e.g., table name or version object_id)
    pub object_id: String,
    /// The type of the object (Namespace or Table)
    pub object_type: ObjectType,
    /// The storage location (e.g., directory name for tables)
    pub location: Option<String>,
    /// Additional metadata serialized as JSON
    pub metadata: Option<String>,
}

struct CopyOnWriteMutation<T> {
    result: T,
    has_changes: bool,
}

impl<T> CopyOnWriteMutation<T> {
    fn updated(result: T) -> Self {
        Self {
            result,
            has_changes: true,
        }
    }

    fn unchanged(result: T) -> Self {
        Self {
            result,
            has_changes: false,
        }
    }
}

struct ManifestIndexBuildInput {
    index_name: &'static str,
    column_name: &'static str,
    params: ScalarIndexParams,
    field: Field,
    stream: SendableRecordBatchStream,
}

struct ManifestTrainedIndex {
    index_name: &'static str,
    column_name: &'static str,
    uuid: Uuid,
    created_index: CreatedIndex,
}

struct ManifestRowValue {
    object_id: String,
    object_type: ObjectType,
    location: Option<String>,
    metadata: Option<String>,
    base_objects: Option<Vec<String>>,
}

struct ManifestOutputRow<'a> {
    object_id: &'a str,
    object_type: ObjectType,
    location: Option<&'a str>,
    metadata: Option<&'a str>,
    base_objects: Option<&'a [String]>,
}

#[derive(Default)]
struct ManifestIndexAccumulator {
    object_ids: BTreeMap<Arc<str>, u64>,
    object_types: BTreeMap<&'static str, RoaringBitmap>,
    base_objects_values: Vec<Option<Vec<String>>>,
    base_objects_row_ids: Vec<u64>,
    row_count: u64,
}

impl ManifestIndexAccumulator {
    fn next_row_id(&self) -> Result<u64> {
        if self.row_count >= u64::from(u32::MAX) {
            return Err(NamespaceError::Internal {
                message: format!(
                    "Manifest rewrite exceeded maximum single-fragment row count: {}",
                    self.row_count
                ),
            }
            .into());
        }
        Ok(self.row_count)
    }

    fn push(&mut self, row: &ManifestOutputRow<'_>) -> Result<u64> {
        let row_id = self.next_row_id()?;
        if self
            .object_ids
            .insert(Arc::<str>::from(row.object_id), row_id)
            .is_some()
        {
            return Err(NamespaceError::Internal {
                message: format!("Manifest contains duplicate object_id '{}'", row.object_id),
            }
            .into());
        }
        self.object_types
            .entry(row.object_type.as_str())
            .or_default()
            .insert(row_id as u32);
        self.base_objects_values
            .push(row.base_objects.map(|objects| objects.to_vec()));
        self.base_objects_row_ids.push(row_id);
        self.row_count += 1;
        Ok(row_id)
    }
}

struct ManifestBatchBuilder {
    object_ids: Vec<String>,
    object_types: Vec<&'static str>,
    locations: Vec<Option<String>>,
    metadatas: Vec<Option<String>>,
    base_objects: Vec<Option<Vec<String>>>,
}

impl ManifestBatchBuilder {
    fn new() -> Self {
        Self {
            object_ids: Vec::new(),
            object_types: Vec::new(),
            locations: Vec::new(),
            metadatas: Vec::new(),
            base_objects: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.object_ids.is_empty()
    }

    fn append(
        &mut self,
        index_data: &mut ManifestIndexAccumulator,
        row: ManifestOutputRow<'_>,
    ) -> Result<()> {
        index_data.push(&row)?;
        self.object_ids.push(row.object_id.to_string());
        self.object_types.push(row.object_type.as_str());
        self.locations.push(row.location.map(ToString::to_string));
        self.metadatas.push(row.metadata.map(ToString::to_string));
        self.base_objects
            .push(row.base_objects.map(|objects| objects.to_vec()));
        Ok(())
    }

    fn finish(self) -> Result<RecordBatch> {
        let base_objects_array = ManifestNamespace::base_objects_array(&self.base_objects);
        RecordBatch::try_new(
            ManifestNamespace::manifest_schema(),
            vec![
                Arc::new(StringArray::from(self.object_ids)),
                Arc::new(StringArray::from(self.object_types)),
                Arc::new(StringArray::from(self.locations)),
                Arc::new(StringArray::from(self.metadatas)),
                Arc::new(base_objects_array),
            ],
        )
        .map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to create manifest snapshot batch: {:?}", e),
            })
        })
    }
}

/// How to resolve a storage commit conflict (or an ambiguous commit error that did
/// not land) against the latest catalog state, without re-staging the full rewrite.
enum ConflictResolution<O> {
    /// Re-read the latest manifest and re-apply the mutation (upserts, version-range
    /// deletes). The staged data/index files are discarded and a new rewrite is attempted.
    Retry,
    /// Creating these object ids with fail-on-conflict semantics. If any of them now
    /// exists in the latest manifest, the create lost the race and must fail with a
    /// concurrent-modification error; otherwise retry the rewrite.
    FailIfExists(Vec<String>),
    /// Deleting `object_id`. If it is already absent from the latest manifest the delete
    /// has effectively happened, so return `output` as success; otherwise retry.
    SucceedIfAbsent { object_id: String, output: O },
}

/// Whether a manifest commit that returned an error took effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManifestCommitOutcome {
    /// The target version holds our transaction.
    Landed,
    /// The target version holds another transaction, so our staged files are unreferenced.
    NotLanded,
    /// The target version could not be read. Our commit may have landed or may still land,
    /// so the staged files must be kept.
    Unknown,
}

trait ManifestStreamMutation: Send {
    type Output: Clone + Send + 'static;

    fn process_existing_row(
        &mut self,
        row: ManifestRowValue,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()>;

    fn append_rows(
        &mut self,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()>;

    fn finish(&self) -> CopyOnWriteMutation<Self::Output>;

    /// Declares how a storage commit conflict should be resolved against the latest
    /// committed catalog state. Defaults to re-reading and re-applying.
    fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
        ConflictResolution::Retry
    }
}

struct ManifestRewriteShared<M: ManifestStreamMutation> {
    mutation: M,
    has_legacy_ids: bool,
    index_data: Option<ManifestIndexAccumulator>,
    result: Option<CopyOnWriteMutation<M::Output>>,
    error: Option<LanceError>,
}

impl<M: ManifestStreamMutation> ManifestRewriteShared<M> {
    fn new(mutation: M, has_legacy_ids: bool) -> Self {
        Self {
            mutation,
            has_legacy_ids,
            index_data: Some(ManifestIndexAccumulator::default()),
            result: None,
            error: None,
        }
    }
}

/// The namespaces that must exist for a new object, checked against the rows a rewrite
/// reads, so that a namespace dropped after the caller's own check is noticed.
struct ParentNamespaces {
    /// Object ids not seen yet. Ordered, so the outermost missing level is reported.
    missing: BTreeSet<String>,
}

impl ParentNamespaces {
    fn new<'a>(object_ids: impl IntoIterator<Item = &'a str>) -> Self {
        // Names escape the delimiter, so each one in an id ends the id of a parent.
        let missing = object_ids
            .into_iter()
            .flat_map(|id| {
                id.match_indices(DELIMITER)
                    .map(move |(end, _)| id[..end].to_string())
            })
            .collect();
        Self { missing }
    }

    fn observe(&mut self, object_id: &str, object_type: ObjectType) {
        if object_type == ObjectType::Namespace {
            self.missing.remove(object_id);
        }
    }

    fn ensure_all_found(&self) -> Result<()> {
        if let Some(object_id) = self.missing.first() {
            return Err(NamespaceError::NamespaceNotFound {
                message: format!("parent namespace '{}'", object_id),
            }
            .into());
        }
        Ok(())
    }
}

struct UpsertManifestMutation {
    entries: Vec<ManifestEntry>,
    base_objects: Vec<Option<Vec<String>>>,
    entry_positions: HashMap<String, usize>,
    matched: Vec<bool>,
    when_matched: WhenMatched,
    parents: ParentNamespaces,
}

impl UpsertManifestMutation {
    fn new(
        entries: Vec<ManifestEntry>,
        base_objects: Option<Vec<String>>,
        when_matched: WhenMatched,
    ) -> Self {
        let entry_positions = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.object_id.clone(), index))
            .collect();
        let matched = vec![false; entries.len()];
        let mut entry_base_objects = vec![None; entries.len()];
        if !entry_base_objects.is_empty() {
            entry_base_objects[0] = base_objects;
        }
        let mut parents = ParentNamespaces::new(entries.iter().map(|e| e.object_id.as_str()));
        // One batch may add a namespace together with its children.
        for entry in &entries {
            parents.observe(&entry.object_id, entry.object_type);
        }
        Self {
            entries,
            base_objects: entry_base_objects,
            entry_positions,
            matched,
            when_matched,
            parents,
        }
    }

    fn entry_row(&self, index: usize) -> ManifestOutputRow<'_> {
        let entry = &self.entries[index];
        ManifestOutputRow {
            object_id: &entry.object_id,
            object_type: entry.object_type,
            location: entry.location.as_deref(),
            metadata: entry.metadata.as_deref(),
            base_objects: self.base_objects[index].as_deref(),
        }
    }
}

impl ManifestStreamMutation for UpsertManifestMutation {
    type Output = ();

    fn process_existing_row(
        &mut self,
        row: ManifestRowValue,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        self.parents.observe(&row.object_id, row.object_type);
        if let Some(index) = self.entry_positions.get(&row.object_id).copied() {
            match self.when_matched {
                WhenMatched::Fail => {
                    return Err(NamespaceError::ConcurrentModification {
                        message: format!(
                            "Object '{}' was concurrently created by another operation",
                            row.object_id
                        ),
                    }
                    .into());
                }
                WhenMatched::UpdateAll => {
                    if row.location != self.entries[index].location {
                        return Err(table_changed_error(&row.object_id));
                    }
                    self.matched[index] = true;
                    output.append(index_data, self.entry_row(index))?;
                    return Ok(());
                }
                _ => {
                    return Err(NamespaceError::Internal {
                        message: format!(
                            "Unsupported manifest rewrite matched action: {:?}",
                            self.when_matched
                        ),
                    }
                    .into());
                }
            }
        }

        output.append(
            index_data,
            ManifestOutputRow {
                object_id: &row.object_id,
                object_type: row.object_type,
                location: row.location.as_deref(),
                metadata: row.metadata.as_deref(),
                base_objects: row.base_objects.as_deref(),
            },
        )
    }

    fn append_rows(
        &mut self,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        self.parents.ensure_all_found()?;
        for index in 0..self.entries.len() {
            if !self.matched[index] {
                if matches!(self.when_matched, WhenMatched::UpdateAll) {
                    return Err(table_changed_error(&self.entries[index].object_id));
                }
                output.append(index_data, self.entry_row(index))?;
            }
        }
        Ok(())
    }

    fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
        CopyOnWriteMutation::updated(())
    }

    fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
        match self.when_matched {
            // Fail-on-conflict create: a concurrent writer may have created one of these
            // ids. Re-applying would still fail, so check directly instead of re-staging.
            WhenMatched::Fail => ConflictResolution::FailIfExists(
                self.entries.iter().map(|e| e.object_id.clone()).collect(),
            ),
            // Metadata update is last-writer-wins: re-read and re-apply.
            _ => ConflictResolution::Retry,
        }
    }
}

/// The entry an operation read is gone or names another location, so the operation
/// must not touch the files at the location it read.
fn table_changed_error(object_id: &str) -> Error {
    NamespaceError::ConcurrentModification {
        message: format!(
            "Table '{}' was concurrently removed, renamed or replaced by another operation",
            object_id
        ),
    }
    .into()
}

/// Finds tables whose storage a recursive delete of `table_path` would also remove.
/// Registrations can share storage, across namespaces too.
#[derive(Clone)]
struct DropGuard {
    root: String,
    base_path: Path,
    session: Option<Arc<Session>>,
    object_id: String,
    location: String,
    table_path: Path,
}

impl DropGuard {
    fn check(&self, other_id: &str, other_location: &str) -> Result<()> {
        let other_path = ManifestNamespace::resolve_location(
            &self.root,
            &self.base_path,
            self.session.as_ref(),
            other_location,
        )?;
        if self.table_path.prefix_matches(&other_path)
            || other_path.prefix_matches(&self.table_path)
        {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Refusing to drop table '{}': location '{}' overlaps table '{}' at '{}'. Use deregister_table to remove only the registration",
                    self.object_id, self.location, other_id, other_location
                ),
            }
            .into());
        }
        Ok(())
    }
}

struct DeleteObjectMutation {
    object_id: String,
    /// Delete the object only while it is still registered at this location.
    location: Option<String>,
    /// Keep the object if another table uses its files, which the caller will delete.
    drop_guard: Option<DropGuard>,
    overlap: Option<LanceError>,
    deleted: bool,
}

impl ManifestStreamMutation for DeleteObjectMutation {
    /// Whether this mutation deleted the object, rather than finding it already gone.
    type Output = bool;

    fn process_existing_row(
        &mut self,
        row: ManifestRowValue,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        if row.object_id == self.object_id
            && (self.location.is_none() || row.location == self.location)
        {
            self.deleted = true;
            return Ok(());
        }
        if self.overlap.is_none()
            && row.object_type == ObjectType::Table
            && let (Some(guard), Some(location)) = (&self.drop_guard, &row.location)
        {
            self.overlap = guard.check(&row.object_id, location).err();
        }

        output.append(
            index_data,
            ManifestOutputRow {
                object_id: &row.object_id,
                object_type: row.object_type,
                location: row.location.as_deref(),
                metadata: row.metadata.as_deref(),
                base_objects: row.base_objects.as_deref(),
            },
        )
    }

    fn append_rows(
        &mut self,
        _output: &mut ManifestBatchBuilder,
        _index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        // An entry that is already gone is reported by the caller instead.
        if self.deleted
            && let Some(error) = self.overlap.take()
        {
            return Err(error);
        }
        Ok(())
    }

    fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
        if self.deleted {
            CopyOnWriteMutation::updated(true)
        } else {
            CopyOnWriteMutation::unchanged(false)
        }
    }

    fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
        // If a concurrent writer already removed the object, the delete is satisfied.
        ConflictResolution::SucceedIfAbsent {
            object_id: self.object_id.clone(),
            output: false,
        }
    }
}

/// Delete a namespace only if the rewrite finds nothing inside it, so that a child added
/// after the caller's own check is not left without its namespace.
struct DeleteNamespaceMutation {
    object_id: String,
    child_prefix: String,
    child_count: usize,
    deleted: bool,
}

impl DeleteNamespaceMutation {
    fn new(object_id: String) -> Self {
        Self {
            child_prefix: format!("{object_id}{DELIMITER}"),
            object_id,
            child_count: 0,
            deleted: false,
        }
    }
}

impl ManifestStreamMutation for DeleteNamespaceMutation {
    type Output = ();

    fn process_existing_row(
        &mut self,
        row: ManifestRowValue,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        if row.object_id == self.object_id && row.object_type == ObjectType::Namespace {
            self.deleted = true;
            return Ok(());
        }
        if row.object_id.starts_with(&self.child_prefix) {
            self.child_count += 1;
        }

        output.append(
            index_data,
            ManifestOutputRow {
                object_id: &row.object_id,
                object_type: row.object_type,
                location: row.location.as_deref(),
                metadata: row.metadata.as_deref(),
                base_objects: row.base_objects.as_deref(),
            },
        )
    }

    fn append_rows(
        &mut self,
        _output: &mut ManifestBatchBuilder,
        _index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        if self.deleted && self.child_count > 0 {
            return Err(NamespaceError::NamespaceNotEmpty {
                message: format!(
                    "'{}' (contains {} child objects)",
                    self.object_id, self.child_count
                ),
            }
            .into());
        }
        Ok(())
    }

    fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
        if self.deleted {
            CopyOnWriteMutation::updated(())
        } else {
            CopyOnWriteMutation::unchanged(())
        }
    }

    fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
        ConflictResolution::SucceedIfAbsent {
            object_id: self.object_id.clone(),
            output: (),
        }
    }
}

/// Replace one object's identity in a single manifest rewrite.
///
/// The destination row copies every non-identity field from the source row observed by
/// the rewrite, so a concurrent metadata or location update is not replaced with a
/// stale snapshot taken before the commit.
struct RenameObjectMutation {
    source_object_id: String,
    destination_object_id: String,
    source_row: Option<ManifestRowValue>,
    parents: ParentNamespaces,
}

impl RenameObjectMutation {
    fn new(source_object_id: String, destination_object_id: String) -> Self {
        let parents = ParentNamespaces::new([destination_object_id.as_str()]);
        Self {
            source_object_id,
            destination_object_id,
            source_row: None,
            parents,
        }
    }
}

impl ManifestStreamMutation for RenameObjectMutation {
    type Output = ();

    fn process_existing_row(
        &mut self,
        row: ManifestRowValue,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        self.parents.observe(&row.object_id, row.object_type);
        if row.object_id == self.source_object_id {
            self.source_row = Some(row);
            return Ok(());
        }

        if row.object_id == self.destination_object_id {
            return Err(NamespaceError::ConcurrentModification {
                message: format!(
                    "Object '{}' was concurrently created by another operation",
                    row.object_id
                ),
            }
            .into());
        }

        output.append(
            index_data,
            ManifestOutputRow {
                object_id: &row.object_id,
                object_type: row.object_type,
                location: row.location.as_deref(),
                metadata: row.metadata.as_deref(),
                base_objects: row.base_objects.as_deref(),
            },
        )
    }

    fn append_rows(
        &mut self,
        output: &mut ManifestBatchBuilder,
        index_data: &mut ManifestIndexAccumulator,
    ) -> Result<()> {
        self.parents.ensure_all_found()?;
        let source_row =
            self.source_row
                .take()
                .ok_or_else(|| NamespaceError::ConcurrentModification {
                    message: format!(
                        "Object '{}' was concurrently removed by another operation",
                        self.source_object_id
                    ),
                })?;
        if source_row.object_type != ObjectType::Table {
            return Err(NamespaceError::ConcurrentModification {
                message: format!("Object '{}' is no longer a table", self.source_object_id),
            }
            .into());
        }

        output.append(
            index_data,
            ManifestOutputRow {
                object_id: &self.destination_object_id,
                object_type: source_row.object_type,
                location: source_row.location.as_deref(),
                metadata: source_row.metadata.as_deref(),
                base_objects: source_row.base_objects.as_deref(),
            },
        )
    }

    fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
        CopyOnWriteMutation::updated(())
    }

    fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
        // The new name must still be free after losing a commit race; re-applying against
        // the latest manifest is otherwise safe.
        ConflictResolution::FailIfExists(vec![self.destination_object_id.clone()])
    }
}

/// Information about a namespace stored in the manifest
#[derive(Debug, Clone)]
pub struct NamespaceInfo {
    pub namespace: Vec<String>,
    pub name: String,
    pub metadata: Option<HashMap<String, String>>,
}

/// A wrapper around a Dataset that provides concurrent access.
///
/// This can be cloned cheaply. It supports concurrent reads or exclusive writes.
///
/// Manifest rewrites never run old-version cleanup or add an auto-cleanup
/// policy. Policy-free manifests therefore keep contiguous attached versions,
/// so reloads only need to probe the immediate successor manifest. A manifest
/// created by an older Lance release can still carry an auto-cleanup policy,
/// and older writers act on it by removing old versions, which leaves gaps
/// after the held version. While that version carries the policy, reloads
/// resolve the latest version instead.
#[derive(Debug, Clone)]
pub struct DatasetConsistencyWrapper(Arc<RwLock<Dataset>>);

impl DatasetConsistencyWrapper {
    /// Create a new wrapper with the given dataset.
    pub fn new(dataset: Dataset) -> Self {
        Self(Arc::new(RwLock::new(dataset)))
    }

    /// Get an immutable reference to the dataset.
    /// Always reloads to ensure strong consistency.
    pub async fn get(&self) -> Result<DatasetReadGuard<'_>> {
        self.reload().await?;
        let guard = DatasetReadGuard {
            guard: self.0.read().await,
        };
        // Refuse manifests written with a reader feature flag this build does
        // not understand instead of misreading them.
        ensure_readable(guard.metadata())?;
        Ok(guard)
    }

    /// Reload the dataset and return a reference.
    pub async fn get_refreshed(&self) -> Result<DatasetReadGuard<'_>> {
        self.reload().await?;
        let guard = DatasetReadGuard {
            guard: self.0.read().await,
        };
        ensure_readable(guard.metadata())?;
        Ok(guard)
    }

    /// Get a mutable reference to the dataset.
    /// Always reloads to ensure strong consistency.
    ///
    /// Acquires the write lock before reloading so that tokio's write-fairness
    /// prevents reader starvation of the writer.
    pub async fn get_mut(&self) -> Result<DatasetWriteGuard<'_>> {
        let mut write_guard = self.0.write().await;
        Self::reload_under_write_lock(&mut write_guard).await?;
        let guard = DatasetWriteGuard { guard: write_guard };
        ensure_readable(guard.metadata())?;
        ensure_writable(guard.metadata())?;
        Ok(guard)
    }

    /// Provide a known latest version of the dataset.
    ///
    /// This is usually done after some write operation, which inherently will
    /// have the latest version.
    pub async fn set_latest(&self, dataset: Dataset) {
        let mut write_guard = self.0.write().await;
        if dataset.manifest().version > write_guard.manifest().version {
            *write_guard = dataset;
        }
    }

    /// Reload the dataset to the latest version (for the read path).
    ///
    /// Takes a read lock first to check if a reload is needed, then upgrades
    /// to a write lock only if necessary.
    async fn reload(&self) -> Result<()> {
        // First check if we need to reload (with read lock)
        let read_guard = self.0.read().await;
        let dataset_uri = read_guard.uri().to_string();
        let current_version = read_guard.version().version;
        log::debug!(
            "Reload starting for uri={}, current_version={}",
            dataset_uri,
            current_version
        );
        let has_newer_version = Self::has_newer_version(&read_guard).await?;
        log::debug!(
            "Reload checked has_newer_version={} for uri={}, current_version={}",
            has_newer_version,
            dataset_uri,
            current_version
        );
        drop(read_guard);

        // If already up-to-date, return early
        if !has_newer_version {
            log::debug!("Already up-to-date for uri={}", dataset_uri);
            return Ok(());
        }

        // Need to reload, acquire write lock
        let mut write_guard = self.0.write().await;
        Self::reload_under_write_lock(&mut write_guard).await
    }

    /// Reload the dataset while already holding the write lock.
    async fn reload_under_write_lock(
        dataset: &mut tokio::sync::RwLockWriteGuard<'_, Dataset>,
    ) -> Result<()> {
        let dataset_uri = dataset.uri().to_string();
        let current_version = dataset.version().version;
        log::debug!(
            "Reload (under write lock) for uri={}, current_version={}",
            dataset_uri,
            current_version
        );

        if Self::has_newer_version(dataset).await? {
            dataset.checkout_latest().await.map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to checkout latest: {:?}", e),
                })
            })?;
        }

        Ok(())
    }

    /// Return whether a version newer than the held one has been committed.
    ///
    /// Probing the immediate successor avoids resolving the latest manifest on
    /// every namespace read, but misses newer versions once cleanup has removed
    /// the successor. A held version with an auto-cleanup policy can have such
    /// gaps after it, so it resolves the latest version instead.
    async fn has_newer_version(dataset: &Dataset) -> Result<bool> {
        let has_newer_version = if has_auto_cleanup_config(dataset.manifest()) {
            dataset.is_stale().await
        } else {
            dataset.has_successor_version().await
        };
        has_newer_version.map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to check dataset staleness: {:?}", e),
            })
        })
    }
}

pub struct DatasetReadGuard<'a> {
    guard: RwLockReadGuard<'a, Dataset>,
}

impl Deref for DatasetReadGuard<'_> {
    type Target = Dataset;

    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

pub struct DatasetWriteGuard<'a> {
    guard: RwLockWriteGuard<'a, Dataset>,
}

impl Deref for DatasetWriteGuard<'_> {
    type Target = Dataset;

    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl DerefMut for DatasetWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

/// Manifest-based namespace implementation
///
/// Uses a special `__manifest` Lance table to track tables and nested namespaces.
pub struct ManifestNamespace {
    root: String,
    storage_options: Option<HashMap<String, String>>,
    session: Option<Arc<Session>>,
    storage: Arc<Storage>,
    base_path: Path,
    manifest_dataset: DatasetConsistencyWrapper,
    /// Whether directory listing is enabled in dual mode
    /// If true, root namespace tables use {table_name}.lance naming
    /// If false, they use namespace-prefixed names
    dir_listing_enabled: bool,
    /// Whether copy-on-write manifest rewrites should build replacement indices.
    /// Defaults to true.
    inline_optimization_enabled: bool,
    /// Number of retries for commit operations on the manifest table.
    /// If None, defaults to [`lance_table::io::commit::CommitConfig`] default (20).
    commit_retries: Option<u32>,
    /// Serialize manifest mutations within a single namespace instance so concurrent
    /// create/drop calls do not compete with each other on the same in-memory snapshot.
    manifest_mutation_lock: Arc<Mutex<()>>,
}

impl std::fmt::Debug for ManifestNamespace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManifestNamespace")
            .field("root", &self.root)
            .field("storage_options", &self.storage_options)
            .field("dir_listing_enabled", &self.dir_listing_enabled)
            .field(
                "inline_optimization_enabled",
                &self.inline_optimization_enabled,
            )
            .finish()
    }
}

/// Convert a Lance commit error to an appropriate namespace error.
///
/// Maps lance commit errors to namespace errors:
/// - `CommitConflict`: version collision retries exhausted -> Throttling (safe to retry)
/// - `TooMuchWriteContention`: RetryableCommitConflict (semantic conflict) retries exhausted -> ConcurrentModification
/// - `IncompatibleTransaction`: incompatible concurrent change -> ConcurrentModification
/// - `InvalidInput`: the request itself is invalid (e.g. it adds an existing column) -> InvalidInput
/// - Errors containing "matched/duplicate/already exists": ConcurrentModification (from WhenMatched::Fail)
/// - Other errors: IO error with the operation description
fn convert_lance_commit_error(e: &LanceError, operation: &str, object_id: Option<&str>) -> Error {
    match e {
        // CommitConflict: version collision retries exhausted -> Throttling (safe to retry)
        LanceError::CommitConflict { .. } => NamespaceError::Throttling {
            message: format!("Too many concurrent writes, please retry later: {:?}", e),
            retry_after: None,
        }
        .into(),
        // TooMuchWriteContention: RetryableCommitConflict (semantic conflict) retries exhausted -> ConcurrentModification
        // IncompatibleTransaction: incompatible concurrent change -> ConcurrentModification
        LanceError::TooMuchWriteContention { .. } | LanceError::IncompatibleTransaction { .. } => {
            let message = if let Some(id) = object_id {
                format!(
                    "Object '{}' was concurrently modified by another operation: {:?}",
                    id, e
                )
            } else {
                format!(
                    "Object was concurrently modified by another operation: {:?}",
                    e
                )
            };
            NamespaceError::ConcurrentModification { message }.into()
        }
        // Checked before the message text below: "Column x already exists in the
        // dataset" is a bad request, not a concurrent create.
        LanceError::InvalidInput { .. } => NamespaceError::InvalidInput {
            message: match object_id {
                Some(id) => format!("{} on '{}': {}", operation, id, e),
                None => format!("{}: {}", operation, e),
            },
        }
        .into(),
        // Other errors: check message for semantic conflicts (matched/duplicate from WhenMatched::Fail)
        _ => {
            let error_msg = e.to_string();
            if error_msg.contains("matched")
                || error_msg.contains("duplicate")
                || error_msg.contains("already exists")
            {
                let message = if let Some(id) = object_id {
                    format!(
                        "Object '{}' was concurrently created by another operation: {:?}",
                        id, e
                    )
                } else {
                    format!(
                        "Object was concurrently created by another operation: {:?}",
                        e
                    )
                };
                return NamespaceError::ConcurrentModification { message }.into();
            }
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("{}: {:?}", operation, e),
            })
        }
    }
}

impl ManifestNamespace {
    /// Create a new ManifestNamespace from an existing DirectoryNamespace
    #[allow(clippy::too_many_arguments)]
    pub async fn from_directory(
        root: String,
        storage_options: Option<HashMap<String, String>>,
        session: Option<Arc<Session>>,
        storage: Arc<Storage>,
        base_path: Path,
        dir_listing_enabled: bool,
        inline_optimization_enabled: bool,
        commit_retries: Option<u32>,
    ) -> Result<Self> {
        let manifest_dataset =
            Self::ensure_manifest_table_up_to_date(&root, &storage_options, session.clone())
                .await?;

        Ok(Self::new(
            root,
            storage_options,
            session,
            storage,
            base_path,
            manifest_dataset,
            dir_listing_enabled,
            inline_optimization_enabled,
            commit_retries,
        ))
    }

    /// Open an existing manifest dataset without creating or migrating it.
    #[allow(clippy::too_many_arguments)]
    pub async fn open_from_directory(
        root: String,
        storage_options: Option<HashMap<String, String>>,
        session: Option<Arc<Session>>,
        storage: Arc<Storage>,
        base_path: Path,
        dir_listing_enabled: bool,
        inline_optimization_enabled: bool,
        commit_retries: Option<u32>,
    ) -> Result<Self> {
        let manifest_dataset =
            Self::open_manifest_table(&root, &storage_options, session.clone()).await?;

        Ok(Self::new(
            root,
            storage_options,
            session,
            storage,
            base_path,
            manifest_dataset,
            dir_listing_enabled,
            inline_optimization_enabled,
            commit_retries,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        root: String,
        storage_options: Option<HashMap<String, String>>,
        session: Option<Arc<Session>>,
        storage: Arc<Storage>,
        base_path: Path,
        manifest_dataset: DatasetConsistencyWrapper,
        dir_listing_enabled: bool,
        inline_optimization_enabled: bool,
        commit_retries: Option<u32>,
    ) -> Self {
        Self {
            root,
            storage_options,
            session,
            storage,
            base_path,
            manifest_dataset,
            dir_listing_enabled,
            inline_optimization_enabled,
            commit_retries,
            manifest_mutation_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Build an object ID, escaping `%` and `$` within each name.
    pub fn build_object_id(namespace: &[String], name: &str) -> String {
        if namespace.is_empty() {
            Self::escape_object_name(name)
        } else {
            let mut id = Self::str_object_id(namespace);
            id.push_str(DELIMITER);
            id.push_str(&Self::escape_object_name(name));
            id
        }
    }

    fn escape_object_name(name: &str) -> String {
        name.replace('%', "%25").replace('$', "%24")
    }

    /// Parse an escaped object ID into its namespace path and name.
    pub fn parse_object_id(object_id: &str) -> (Vec<String>, String) {
        let mut parts: Vec<String> = object_id
            .split(DELIMITER)
            .map(|part| part.replace("%24", "$").replace("%25", "%"))
            .collect();
        let name = parts.pop().unwrap_or_default();
        (parts, name)
    }

    /// Split an object ID (vec of strings) into namespace and table name
    pub fn split_object_id(object_id: &[String]) -> (Vec<String>, String) {
        if object_id.len() == 1 {
            (vec![], object_id[0].clone())
        } else {
            (
                object_id[..object_id.len() - 1].to_vec(),
                object_id[object_id.len() - 1].clone(),
            )
        }
    }

    /// Convert an ID to an escaped object_id string, using `$` between levels.
    pub fn str_object_id(object_id: &[String]) -> String {
        object_id
            .iter()
            .map(|part| Self::escape_object_name(part))
            .collect::<Vec<_>>()
            .join(DELIMITER)
    }

    // Unflagged catalogs used every `$` as a separator. A request containing a
    // literal `$` must never fall back to a legacy key belonging to another ID.
    fn stored_object_id(object_id: &str, has_escaped_ids: bool) -> Option<String> {
        if has_escaped_ids {
            return Some(object_id.to_string());
        }
        let (namespace, name) = Self::parse_object_id(object_id);
        if namespace.iter().any(|part| part.contains('$')) || name.contains('$') {
            return None;
        }
        Some(
            namespace
                .into_iter()
                .chain([name])
                .collect::<Vec<_>>()
                .join(DELIMITER),
        )
    }

    fn canonical_object_id(object_id: &str, has_escaped_ids: bool) -> String {
        if has_escaped_ids {
            object_id.to_string()
        } else {
            object_id.replace('%', "%25")
        }
    }

    fn format_table_id(table_id: &[String]) -> String {
        format!("table id '{}'", Self::str_object_id(table_id))
    }

    /// Generate a new directory name in format: `<hash>_<object_id>`
    /// The hash is used to (1) optimize object store throughput,
    /// (2) have high enough entropy in a short period of time to prevent issues like
    /// failed table creation, delete and create new table of the same name, etc.
    /// The object_id is added after the hash to ensure
    /// dir name uniqueness and make debugging easier.
    pub fn generate_dir_name(object_id: &str) -> String {
        // Generate a random number for uniqueness
        let random_num: u64 = rand::random();

        // Create hash from random number + object_id
        let mut hasher = DefaultHasher::new();
        random_num.hash(&mut hasher);
        object_id.hash(&mut hasher);
        let hash = hasher.finish();

        // Format as lowercase hex (8 characters - sufficient entropy for uniqueness)
        format!("{:08x}_{}", (hash & 0xFFFFFFFF) as u32, object_id)
    }

    /// Resolves `relative_location` under `root` through the store's provider, as
    /// the writer does, and anchors the result at `base_path`.
    ///
    /// `uri_to_url` resolves a relative root against the current directory on every
    /// call, so the root it gives can differ from the one `base_path` was built
    /// from. The root is resolved once, and both paths are derived from that one
    /// URI, so a change of directory between them cannot mix two roots. Only the
    /// provider's encoding of the relative segments is taken from the resolved
    /// URI; they are joined to `base_path`, captured when the namespace was built.
    pub(crate) fn provider_path_under_base(
        registry: Arc<StorageRegistry>,
        root: &str,
        base_path: &Path,
        relative_location: &str,
    ) -> Result<Path> {
        let root_uri = Self::construct_full_uri(root, "")?;
        let resolved_root = Storage::extract_path_from_uri(registry.clone(), &root_uri)?;
        let resolved = Storage::extract_path_from_uri(
            registry,
            &Self::construct_full_uri(&root_uri, relative_location)?,
        )?;
        let suffix = resolved.prefix_match(&resolved_root).ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!(
                    "Resolved location '{resolved}' is not under the namespace root '{resolved_root}'"
                ),
            })
        })?;
        Ok(base_path.parts().chain(suffix).collect())
    }

    /// Construct a full URI from root and relative location
    pub(crate) fn construct_full_uri(root: &str, relative_location: &str) -> Result<String> {
        let mut base_url = lance_io::storage::uri_to_url(root)?;

        // Ensure the base URL has a trailing slash so that path segment mutation
        // appends rather than replaces the last path segment.
        // Without this fix, appending "table.lance" to "s3://bucket/path/subdir"
        // would incorrectly produce "s3://bucket/path/table.lance" (missing subdir).
        if !base_url.path().ends_with('/') {
            base_url.set_path(&format!("{}/", base_url.path()));
        }

        let mut full_url = base_url.clone();
        full_url
            .path_segments_mut()
            .map_err(|_| {
                lance_core::Error::from(NamespaceError::InvalidInput {
                    message: format!("Cannot modify path segments for URI '{}'", root),
                })
            })?
            .pop_if_empty()
            .extend(
                relative_location
                    .split('/')
                    .filter(|segment| !segment.is_empty()),
            );

        // Clear any query string to avoid trailing "?" in the URL.
        // Use set_query(None) instead of set_query("") because the latter
        // would still add a trailing '?' to the URL when serialized.
        full_url.set_query(None);

        Ok(full_url.to_string())
    }

    fn string_list_array(values: &[Option<Vec<String>>], child_name: &str) -> ListArray {
        let string_builder = StringBuilder::new();
        let mut list_builder = ListBuilder::new(string_builder).with_field(Arc::new(Field::new(
            child_name,
            DataType::Utf8,
            true,
        )));
        for value in values {
            match value {
                Some(objects) => {
                    for object in objects {
                        list_builder.values().append_value(object);
                    }
                    list_builder.append(true);
                }
                None => list_builder.append_null(),
            }
        }
        list_builder.finish()
    }

    fn base_objects_array(values: &[Option<Vec<String>>]) -> ListArray {
        Self::string_list_array(values, "object_id")
    }

    /// Schema for a manifest index training stream: BTree, Bitmap, and
    /// LabelList all read their id column as `ROW_ADDR`, never `ROW_ID` (see
    /// `BTREE_ROW_ADDR_DOMAIN_VERSION`, `BITMAP_ROW_ADDR_DOMAIN_VERSION`, and
    /// `LABEL_LIST_ROW_ADDR_DOMAIN_VERSION`). The counter these streams number
    /// rows with is already an address, not a row id -- see the single
    /// fragment id 0 invariant in `rewrite_manifest` -- so only the column
    /// name matters, not the values.
    fn value_row_addr_schema(value_field: Field) -> SchemaRef {
        Arc::new(ArrowSchema::new(vec![
            value_field,
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]))
    }

    fn string_row_id_batch(
        schema: SchemaRef,
        values: Vec<String>,
        row_ids: Vec<u64>,
    ) -> Result<RecordBatch> {
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(values)),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .map_err(Into::into)
    }

    fn list_row_id_batch(
        schema: SchemaRef,
        values: Vec<Option<Vec<String>>>,
        row_ids: Vec<u64>,
    ) -> Result<RecordBatch> {
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Self::string_list_array(&values, "item")),
                Arc::new(UInt64Array::from(row_ids)),
            ],
        )
        .map_err(Into::into)
    }

    fn object_id_index_stream(object_ids: BTreeMap<Arc<str>, u64>) -> SendableRecordBatchStream {
        let schema =
            Self::value_row_addr_schema(Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false));
        let stream_schema = schema.clone();
        let stream = stream::unfold(
            (object_ids.into_iter(), false, schema),
            |(mut iter, emitted, schema)| async move {
                let mut values = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                let mut row_ids = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                for _ in 0..MANIFEST_INDEX_BATCH_SIZE {
                    let Some((value, row_id)) = iter.next() else {
                        break;
                    };
                    values.push(value.to_string());
                    row_ids.push(row_id);
                }
                if values.is_empty() {
                    if emitted {
                        None
                    } else {
                        let batch = Self::string_row_id_batch(schema.clone(), values, row_ids)
                            .map_err(|err| DataFusionError::External(Box::new(err)));
                        Some((batch, (iter, true, schema)))
                    }
                } else {
                    let batch = Self::string_row_id_batch(schema.clone(), values, row_ids)
                        .map_err(|err| DataFusionError::External(Box::new(err)));
                    Some((batch, (iter, true, schema)))
                }
            },
        );
        Box::pin(DatafusionRecordBatchStreamAdapter::new(
            stream_schema,
            stream.fuse(),
        ))
    }

    fn object_type_index_stream(
        object_types: BTreeMap<&'static str, RoaringBitmap>,
    ) -> SendableRecordBatchStream {
        // Like `object_id_index_stream`, but for Bitmap: Bitmap training also
        // reads its id column as `ROW_ADDR`, never `ROW_ID` (see
        // `BITMAP_ROW_ADDR_DOMAIN_VERSION`). Only the column name needs to
        // change, not the values -- see `value_row_addr_schema`.
        let schema =
            Self::value_row_addr_schema(Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false));
        let stream_schema = schema.clone();
        let entries = object_types
            .into_iter()
            .map(|(value, bitmap)| {
                (
                    value,
                    Box::new(bitmap.into_iter()) as Box<dyn Iterator<Item = u32> + Send>,
                )
            })
            .collect::<Vec<_>>()
            .into_iter();
        let stream = stream::unfold(
            (entries, None, false, schema),
            |(mut entries, mut current, emitted, schema)| async move {
                let mut values = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                let mut row_ids = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                while values.len() < MANIFEST_INDEX_BATCH_SIZE {
                    if current.is_none() {
                        current = entries.next();
                    }
                    let Some((value, iter)) = current.as_mut() else {
                        break;
                    };
                    if let Some(row_id) = iter.next() {
                        values.push((*value).to_string());
                        row_ids.push(u64::from(row_id));
                    } else {
                        current = None;
                    }
                }

                if values.is_empty() {
                    if emitted {
                        None
                    } else {
                        let batch = Self::string_row_id_batch(schema.clone(), values, row_ids)
                            .map_err(|err| DataFusionError::External(Box::new(err)));
                        Some((batch, (entries, current, true, schema)))
                    }
                } else {
                    let batch = Self::string_row_id_batch(schema.clone(), values, row_ids)
                        .map_err(|err| DataFusionError::External(Box::new(err)));
                    Some((batch, (entries, current, true, schema)))
                }
            },
        );
        Box::pin(DatafusionRecordBatchStreamAdapter::new(
            stream_schema,
            stream.fuse(),
        ))
    }

    fn base_objects_index_stream(
        base_objects_values: Vec<Option<Vec<String>>>,
        base_objects_row_ids: Vec<u64>,
    ) -> SendableRecordBatchStream {
        // Like `object_type_index_stream`, but for LabelList: LabelList
        // training also reads its id column as `ROW_ADDR`, never `ROW_ID`
        // (see `LABEL_LIST_ROW_ADDR_DOMAIN_VERSION`). Only the column name
        // needs to change, not the values -- see `value_row_addr_schema`.
        let schema = Self::value_row_addr_schema(BASE_OBJECTS_VALUE_FIELD.clone());
        let stream_schema = schema.clone();
        let stream = stream::unfold(
            (
                base_objects_values.into_iter().zip(base_objects_row_ids),
                false,
                schema,
            ),
            |(mut iter, emitted, schema)| async move {
                let mut values = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                let mut row_ids = Vec::with_capacity(MANIFEST_INDEX_BATCH_SIZE);
                for _ in 0..MANIFEST_INDEX_BATCH_SIZE {
                    let Some((value, row_id)) = iter.next() else {
                        break;
                    };
                    values.push(value);
                    row_ids.push(row_id);
                }
                if values.is_empty() {
                    if emitted {
                        None
                    } else {
                        let batch = Self::list_row_id_batch(schema.clone(), values, row_ids)
                            .map_err(|err| DataFusionError::External(Box::new(err)));
                        Some((batch, (iter, true, schema)))
                    }
                } else {
                    let batch = Self::list_row_id_batch(schema.clone(), values, row_ids)
                        .map_err(|err| DataFusionError::External(Box::new(err)));
                    Some((batch, (iter, true, schema)))
                }
            },
        );
        Box::pin(DatafusionRecordBatchStreamAdapter::new(
            stream_schema,
            stream.fuse(),
        ))
    }

    async fn train_manifest_index(
        dataset: &Dataset,
        registry: Arc<IndexPluginRegistry>,
        input: ManifestIndexBuildInput,
        index_uuid: Uuid,
    ) -> Result<ManifestTrainedIndex> {
        let index_store = LanceIndexStore::from_dataset_for_new(dataset, &index_uuid)?;
        let trainer = registry
            .get_plugin_by_name(&input.params.index_type)?
            .basic_trainer()
            .ok_or_else(|| {
                lance_core::Error::invalid_input_source(
                    format!(
                        "The '{}' index type does not support basic training, please refer to the index's documentation for more details on how to create this index.",
                        input.params.index_type
                    )
                    .into(),
                )
            })?;
        let training_request = trainer
            .new_training_request(input.params.params.as_deref().unwrap_or("{}"), &input.field)?;
        let created_index = trainer
            .train_index(
                input.stream,
                &index_store,
                training_request,
                None,
                noop_progress(),
            )
            .await?;
        Ok(ManifestTrainedIndex {
            index_name: input.index_name,
            column_name: input.column_name,
            uuid: index_uuid,
            created_index,
        })
    }

    fn manifest_index_metadata(
        lance_schema: &lance_core::datatypes::Schema,
        fragment_bitmap: &RoaringBitmap,
        dataset_version: u64,
        trained_index: ManifestTrainedIndex,
    ) -> Result<IndexMetadata> {
        let mut metadata = IndexMetadata {
            uuid: trained_index.uuid,
            fields: vec![lance_schema.field_id(trained_index.column_name)?],
            covering_fields: vec![],
            name: trained_index.index_name.to_string(),
            dataset_version,
            fragment_bitmap: Some(fragment_bitmap.clone()),
            index_details: Some(Arc::new(trained_index.created_index.index_details)),
            index_version: trained_index.created_index.index_version as i32,
            created_at: None,
            base_id: None,
            files: Some(index_files_to_table(trained_index.created_index.files)),
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        // Trained from the table's rows: the current layout.
        metadata.minor_version = lance::index::current_minor_version(&metadata).unwrap_or_default();
        Ok(metadata)
    }

    fn manifest_fragment_bitmap(manifest: &Manifest) -> Result<RoaringBitmap> {
        let mut bitmap = RoaringBitmap::new();
        for fragment in manifest.fragments.iter() {
            let fragment_id = u32::try_from(fragment.id).map_err(|_| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Manifest fragment id {} exceeds u32", fragment.id),
                })
            })?;
            bitmap.insert(fragment_id);
        }
        Ok(bitmap)
    }

    fn manifest_from_overwrite_transaction(
        previous: &Manifest,
        schema: lance_core::datatypes::Schema,
        fragments: &[Fragment],
    ) -> Manifest {
        let mut next_fragment_id = 0;
        let mut fragments = fragments
            .iter()
            .cloned()
            .map(|mut fragment| {
                if fragment.id == 0 {
                    fragment.id = next_fragment_id;
                    next_fragment_id += 1;
                }
                fragment
            })
            .collect::<Vec<_>>();
        fragments.sort_by_key(|fragment| fragment.id);
        let mut manifest = Manifest::new_from_previous(previous, schema, Arc::new(fragments));
        // Drop a legacy auto-cleanup policy so later commits, including those of
        // older writers that inherit this config, stop removing old versions.
        manifest
            .config
            .retain(|key, _| !key.starts_with(AUTO_CLEANUP_CONFIG_PREFIX));
        manifest
    }

    async fn build_manifest_indices(
        dataset: &Dataset,
        manifest: &Manifest,
        index_data: ManifestIndexAccumulator,
        index_uuids: [Uuid; 3],
    ) -> Result<Vec<IndexMetadata>> {
        let fragment_bitmap = Self::manifest_fragment_bitmap(manifest)?;
        let schema = &manifest.schema;
        let ManifestIndexAccumulator {
            object_ids,
            object_types,
            base_objects_values,
            base_objects_row_ids,
            ..
        } = index_data;
        let [object_id_uuid, object_type_uuid, base_objects_uuid] = index_uuids;
        let registry = IndexPluginRegistry::with_default_plugins();

        let dataset_version = manifest.version;
        let object_id_index_fut = Self::build_manifest_index(
            dataset,
            registry.clone(),
            schema,
            ManifestIndexBuildInput {
                index_name: OBJECT_ID_INDEX_NAME,
                column_name: "object_id",
                params: ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                field: Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
                stream: Self::object_id_index_stream(object_ids),
            },
            &fragment_bitmap,
            dataset_version,
            object_id_uuid,
        );
        let object_type_index_fut = Self::build_manifest_index(
            dataset,
            registry.clone(),
            schema,
            ManifestIndexBuildInput {
                index_name: OBJECT_TYPE_INDEX_NAME,
                column_name: "object_type",
                params: ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
                field: Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
                stream: Self::object_type_index_stream(object_types),
            },
            &fragment_bitmap,
            dataset_version,
            object_type_uuid,
        );
        let base_objects_index_fut = Self::build_manifest_index(
            dataset,
            registry,
            schema,
            ManifestIndexBuildInput {
                index_name: BASE_OBJECTS_INDEX_NAME,
                column_name: "base_objects",
                params: ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
                field: BASE_OBJECTS_VALUE_FIELD.clone(),
                stream: Self::base_objects_index_stream(base_objects_values, base_objects_row_ids),
            },
            &fragment_bitmap,
            dataset_version,
            base_objects_uuid,
        );

        let (object_id_index, object_type_index, base_objects_index) = futures::join!(
            object_id_index_fut,
            object_type_index_fut,
            base_objects_index_fut
        );

        Ok(vec![
            object_id_index?,
            object_type_index?,
            base_objects_index?,
        ])
    }

    async fn build_manifest_index(
        dataset: &Dataset,
        registry: Arc<IndexPluginRegistry>,
        lance_schema: &lance_core::datatypes::Schema,
        input: ManifestIndexBuildInput,
        fragment_bitmap: &RoaringBitmap,
        dataset_version: u64,
        index_uuid: Uuid,
    ) -> Result<IndexMetadata> {
        let trained_index =
            Self::train_manifest_index(dataset, registry, input, index_uuid).await?;
        Self::manifest_index_metadata(
            lance_schema,
            fragment_bitmap,
            dataset_version,
            trained_index,
        )
    }

    /// Get the manifest schema
    fn manifest_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            // Set unenforced primary key on object_id for bloom filter conflict detection
            Field::new("object_id", DataType::Utf8, false).with_metadata(HashMap::from([(
                LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_string(),
                "0".to_string(),
            )])),
            Field::new("object_type", DataType::Utf8, false),
            Field::new("location", DataType::Utf8, true),
            Field::new("metadata", DataType::Utf8, true),
            Field::new(
                "base_objects",
                DataType::List(Arc::new(Field::new("object_id", DataType::Utf8, true))),
                true,
            ),
        ]))
    }

    /// Get a scanner for the manifest dataset
    async fn manifest_scanner(&self) -> Result<(Scanner, bool)> {
        let dataset_guard = self.manifest_dataset.get().await?;
        let has_escaped_ids =
            reader_flags(dataset_guard.metadata())? & FLAG_ESCAPED_OBJECT_IDS != 0;
        Ok((dataset_guard.scan(), has_escaped_ids))
    }

    /// Helper to execute a scanner and collect results into a Vec
    async fn execute_scanner(scanner: Scanner) -> Result<Vec<RecordBatch>> {
        let mut stream = scanner.try_into_stream().await.map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to create stream: {:?}", e),
            })
        })?;

        let mut batches = Vec::new();
        while let Some(batch) = stream.next().await {
            batches.push(batch.map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to read batch: {:?}", e),
                })
            })?);
        }

        Ok(batches)
    }

    /// Helper to get a string column from a record batch
    fn get_string_column<'a>(batch: &'a RecordBatch, column_name: &str) -> Result<&'a StringArray> {
        let column = batch.column_by_name(column_name).ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Column '{}' not found", column_name),
            })
        })?;
        column
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Column '{}' is not a string array", column_name),
                })
            })
    }

    fn required_string_value<'a>(
        array: &'a StringArray,
        row: usize,
        column_name: &str,
    ) -> Result<&'a str> {
        if array.is_null(row) {
            return Err(NamespaceError::Internal {
                message: format!("Manifest column '{}' has null at row {}", column_name, row),
            }
            .into());
        }
        Ok(array.value(row))
    }

    fn optional_string_value(array: &StringArray, row: usize) -> Option<String> {
        (!array.is_null(row)).then(|| array.value(row).to_string())
    }

    fn base_objects_column_values(batch: &RecordBatch) -> Result<Vec<Option<Vec<String>>>> {
        let Some(column) = batch.column_by_name("base_objects") else {
            return Ok(vec![None; batch.num_rows()]);
        };
        let array = column.as_any().downcast_ref::<ListArray>().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!(
                    "Column 'base_objects' is not a list array: {:?}",
                    column.data_type()
                ),
            })
        })?;

        let mut values = Vec::with_capacity(batch.num_rows());
        for row in 0..batch.num_rows() {
            if array.is_null(row) {
                values.push(None);
                continue;
            }
            let row_values = array.value(row);
            let row_values = row_values
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    lance_core::Error::from(NamespaceError::Internal {
                        message: "Column 'base_objects' values are not strings".to_string(),
                    })
                })?;
            let mut objects = Vec::with_capacity(row_values.len());
            for value_index in 0..row_values.len() {
                if row_values.is_null(value_index) {
                    return Err(NamespaceError::Internal {
                        message: format!(
                            "Manifest column 'base_objects' has null item at row {} item {}",
                            row, value_index
                        ),
                    }
                    .into());
                }
                objects.push(row_values.value(value_index).to_string());
            }
            values.push(Some(objects));
        }
        Ok(values)
    }

    async fn manifest_projected_stream(dataset: &Dataset) -> Result<SendableRecordBatchStream> {
        let mut scanner = dataset.scan();
        scanner
            .project(&[
                "object_id",
                "object_type",
                "location",
                "metadata",
                "base_objects",
            ])
            .map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to project manifest columns: {:?}", e),
                })
            })?;
        let stream = scanner.try_into_stream().await.map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to create manifest stream: {:?}", e),
            })
        })?;
        let schema = stream.schema();
        let stream = stream.map_err(|err| DataFusionError::External(Box::new(err)));
        Ok(Box::pin(DatafusionRecordBatchStreamAdapter::new(
            schema,
            stream.fuse(),
        )))
    }

    fn manifest_rewrite_commit_retries(&self) -> u32 {
        self.commit_retries
            .unwrap_or(DEFAULT_MANIFEST_REWRITE_COMMIT_RETRIES)
    }

    fn lock_manifest_rewrite_shared<M: ManifestStreamMutation>(
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> Result<StdMutexGuard<'_, ManifestRewriteShared<M>>> {
        shared.lock().map_err(|_| {
            lance_core::Error::from(NamespaceError::Internal {
                message: "Manifest rewrite state mutex was poisoned".to_string(),
            })
        })
    }

    fn set_manifest_rewrite_error<M: ManifestStreamMutation>(
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
        err: LanceError,
    ) {
        match shared.lock() {
            Ok(mut guard) => {
                guard.error = Some(err);
            }
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                guard.error = Some(err);
            }
        }
    }

    fn take_manifest_rewrite_error<M: ManifestStreamMutation>(
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> Result<Option<LanceError>> {
        let mut guard = Self::lock_manifest_rewrite_shared(shared)?;
        Ok(guard.error.take())
    }

    fn process_manifest_rewrite_batch<M: ManifestStreamMutation>(
        batch: RecordBatch,
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> Result<Option<RecordBatch>> {
        let object_ids = Self::get_string_column(&batch, "object_id")?;
        let object_types = Self::get_string_column(&batch, "object_type")?;
        let locations = Self::get_string_column(&batch, "location")?;
        let metadatas = Self::get_string_column(&batch, "metadata")?;
        let base_objects = Self::base_objects_column_values(&batch)?;
        let mut output = ManifestBatchBuilder::new();
        let mut guard = Self::lock_manifest_rewrite_shared(shared)?;
        let mut index_data = guard.index_data.take().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: "Manifest rewrite index state is unavailable".to_string(),
            })
        })?;
        for (row, base_objects) in base_objects.into_iter().enumerate().take(batch.num_rows()) {
            let has_escaped_ids = !guard.has_legacy_ids;
            let row_value = ManifestRowValue {
                object_id: Self::canonical_object_id(
                    Self::required_string_value(object_ids, row, "object_id")?,
                    has_escaped_ids,
                ),
                object_type: ObjectType::parse(Self::required_string_value(
                    object_types,
                    row,
                    "object_type",
                )?)?,
                location: Self::optional_string_value(locations, row),
                metadata: Self::optional_string_value(metadatas, row),
                base_objects: base_objects.map(|objects| {
                    objects
                        .into_iter()
                        .map(|id| Self::canonical_object_id(&id, has_escaped_ids))
                        .collect()
                }),
            };
            guard
                .mutation
                .process_existing_row(row_value, &mut output, &mut index_data)?;
        }
        guard.index_data = Some(index_data);
        if output.is_empty() {
            return Ok(None);
        }
        Ok(Some(output.finish()?))
    }

    fn finish_manifest_rewrite_stream<M: ManifestStreamMutation>(
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> Result<Option<RecordBatch>> {
        let mut output = ManifestBatchBuilder::new();
        let mut guard = Self::lock_manifest_rewrite_shared(shared)?;
        let mut index_data = guard.index_data.take().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: "Manifest rewrite index state is unavailable".to_string(),
            })
        })?;
        guard.mutation.append_rows(&mut output, &mut index_data)?;
        let result = guard.mutation.finish();
        let force_empty_batch = index_data.row_count == 0;
        guard.result = Some(result);
        guard.index_data = Some(index_data);
        if output.is_empty() && !force_empty_batch {
            Ok(None)
        } else {
            Ok(Some(output.finish()?))
        }
    }

    fn manifest_rewrite_output_stream<M: ManifestStreamMutation + 'static>(
        source: SendableRecordBatchStream,
        shared: Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> SendableRecordBatchStream {
        enum Phase {
            Source,
            Finish,
            Done,
        }

        let schema = Self::manifest_schema();
        let stream = stream::unfold(
            (source, shared, Phase::Source),
            |(mut source, shared, mut phase)| async move {
                loop {
                    match phase {
                        Phase::Source => match source.next().await {
                            Some(Ok(batch)) => {
                                match Self::process_manifest_rewrite_batch(batch, &shared) {
                                    Ok(Some(batch)) => {
                                        return Some((Ok(batch), (source, shared, phase)));
                                    }
                                    Ok(None) => continue,
                                    Err(err) => {
                                        let message = err.to_string();
                                        Self::set_manifest_rewrite_error(&shared, err);
                                        return Some((
                                            Err(DataFusionError::External(Box::new(
                                                std::io::Error::other(message),
                                            ))),
                                            (source, shared, Phase::Done),
                                        ));
                                    }
                                }
                            }
                            Some(Err(err)) => {
                                return Some((Err(err), (source, shared, Phase::Done)));
                            }
                            None => phase = Phase::Finish,
                        },
                        Phase::Finish => {
                            phase = Phase::Done;
                            match Self::finish_manifest_rewrite_stream(&shared) {
                                Ok(Some(batch)) => {
                                    return Some((Ok(batch), (source, shared, phase)));
                                }
                                Ok(None) => continue,
                                Err(err) => {
                                    let message = err.to_string();
                                    Self::set_manifest_rewrite_error(&shared, err);
                                    return Some((
                                        Err(DataFusionError::External(Box::new(
                                            std::io::Error::other(message),
                                        ))),
                                        (source, shared, Phase::Done),
                                    ));
                                }
                            }
                        }
                        Phase::Done => return None,
                    }
                }
            },
        );
        Box::pin(DatafusionRecordBatchStreamAdapter::new(
            schema,
            stream.fuse(),
        ))
    }

    fn take_manifest_rewrite_result<M: ManifestStreamMutation>(
        shared: &Arc<StdMutex<ManifestRewriteShared<M>>>,
    ) -> Result<(CopyOnWriteMutation<M::Output>, ManifestIndexAccumulator)> {
        let mut guard = Self::lock_manifest_rewrite_shared(shared)?;
        let result = guard.result.take().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: "Manifest rewrite stream did not finish".to_string(),
            })
        })?;
        let index_data = guard.index_data.take().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::Internal {
                message: "Manifest rewrite index state is unavailable".to_string(),
            })
        })?;
        Ok((result, index_data))
    }

    /// Delete the staged (uncommitted) data files and index directories for a rewrite.
    /// Only call this once the rewrite is known *not* to have landed (it was never
    /// submitted, or [`Self::manifest_commit_outcome`] returned `NotLanded`). Otherwise it
    /// would delete files a committed manifest still references.
    async fn cleanup_staged_manifest_files(
        &self,
        storage: &Storage,
        data_files: &HashSet<String>,
        index_uuids: &[Uuid],
    ) {
        let data_dir = self
            .base_path
            .clone()
            .join(MANIFEST_TABLE_NAME)
            .join(LANCE_DATA_DIR);
        for path in data_files {
            let data_path = data_dir.clone().join(path.as_str());
            if let Err(err) = storage.delete(&data_path).await {
                log::warn!(
                    "Failed to clean up uncommitted manifest rewrite data file '{}': {}",
                    data_path,
                    err
                );
            }
        }
        self.cleanup_uncommitted_manifest_index_dirs(storage, index_uuids.iter().copied())
            .await;
    }

    async fn cleanup_uncommitted_manifest_index_dirs(
        &self,
        storage: &Storage,
        index_uuids: impl IntoIterator<Item = Uuid>,
    ) {
        for index_uuid in index_uuids {
            let index_dir = self
                .base_path
                .clone()
                .join(MANIFEST_TABLE_NAME)
                .join(LANCE_INDICES_DIR)
                .join(index_uuid.to_string());
            if let Err(err) = storage.remove_dir_all(index_dir.clone()).await
                && !matches!(err, StorageError::NotFound { .. })
            {
                log::warn!(
                    "Failed to clean up uncommitted manifest rewrite index directory '{}': {}",
                    index_dir,
                    err
                );
            }
        }
    }

    /// Publish the rewritten `__manifest` using the dataset's commit handler.
    /// The overwrite transaction is embedded inline.
    async fn commit_manifest_overwrite(
        &self,
        dataset: &Dataset,
        storage: &Storage,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        transaction: Transaction,
    ) -> std::result::Result<(), CommitError> {
        ensure_can_write_manifest(manifest).map_err(CommitError::from)?;
        apply_feature_flags(manifest, false, false).map_err(CommitError::from)?;
        let timestamp_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        manifest.set_timestamp(timestamp_nanos);
        manifest.update_max_fragment_id();

        let base_path = self.base_path.clone().join(MANIFEST_TABLE_NAME);
        let naming_scheme = dataset.manifest_location().naming_scheme;
        let inline_transaction =
            lance_table::format::Transaction::try_from(&transaction).map_err(CommitError::from)?;
        dataset
            .commit_handler()
            .commit_with_transaction_id(
                manifest,
                indices,
                &base_path,
                storage,
                write_manifest_file_to_path,
                naming_scheme,
                Some(inline_transaction),
                &transaction.uuid,
                transaction.read_version,
            )
            .await
            .map(|_location| ())
    }

    /// After a commit error, determine whether our overwrite landed at `target_version`. A
    /// network failure can leave the manifest committed even though the client observed an
    /// error.
    ///
    /// The commit is recognized by its transaction rather than by its data files, because a
    /// rewrite that empties the catalog stages index files but no data file.
    async fn manifest_commit_outcome(
        &self,
        dataset: &Dataset,
        target_version: u64,
        transaction_uuid: &str,
    ) -> ManifestCommitOutcome {
        match dataset.read_transaction_by_version(target_version).await {
            Ok(Some(committed)) if committed.uuid == transaction_uuid => {
                ManifestCommitOutcome::Landed
            }
            Ok(_) => ManifestCommitOutcome::NotLanded,
            // A missing version is not proof either: a timed-out PUT may still finish
            // after this read.
            Err(err) => {
                log::warn!(
                    "Could not verify the manifest commit for version {}; treating its status \
                     as unknown: {}",
                    target_version,
                    err
                );
                ManifestCommitOutcome::Unknown
            }
        }
    }

    /// Resolve a storage commit conflict against the latest committed catalog state.
    /// Returns `Some(output)` when the mutation's intent is already satisfied (no retry
    /// needed), `Ok(None)` to retry the rewrite, or an error for a terminal conflict.
    async fn resolve_manifest_conflict<O: Clone>(
        &self,
        resolution: &ConflictResolution<O>,
    ) -> Result<Option<O>> {
        match resolution {
            ConflictResolution::Retry => Ok(None),
            ConflictResolution::FailIfExists(object_ids) => {
                for object_id in object_ids {
                    if self.manifest_contains_object(object_id).await? {
                        return Err(NamespaceError::ConcurrentModification {
                            message: format!(
                                "Object '{}' was concurrently created by another operation",
                                object_id
                            ),
                        }
                        .into());
                    }
                }
                Ok(None)
            }
            ConflictResolution::SucceedIfAbsent { object_id, output } => {
                if self.manifest_contains_object(object_id).await? {
                    Ok(None)
                } else {
                    Ok(Some(output.clone()))
                }
            }
        }
    }

    /// Validate that this build can write the current `__manifest` before a
    /// mutating operation performs any side effect (e.g. writing table data), so
    /// a refused write leaves nothing orphaned behind. The eventual
    /// `rewrite_manifest` commit re-checks `ensure_writable` on each retry, so a
    /// concurrent upgrade in between is still caught.
    async fn ensure_manifest_writable(&self) -> Result<()> {
        let dataset_guard = self.manifest_dataset.get().await?;
        ensure_can_write_manifest(dataset_guard.manifest())?;
        ensure_writable(dataset_guard.metadata())
    }

    async fn rewrite_manifest<M, F>(
        &self,
        operation: &str,
        mut make_mutation: F,
    ) -> Result<M::Output>
    where
        M: ManifestStreamMutation + 'static,
        F: FnMut() -> M,
    {
        let _mutation_guard = self.manifest_mutation_lock.lock().await;
        let max_retries = self.manifest_rewrite_commit_retries();
        let mut retries = 0;
        let build_indices = self.inline_optimization_enabled;

        loop {
            let dataset_guard = self.manifest_dataset.get_refreshed().await?;
            ensure_can_write_manifest(dataset_guard.manifest())?;
            let dataset = Arc::new(dataset_guard.clone());
            drop(dataset_guard);
            // The namespace format has its own capabilities in table metadata,
            // separate from the Lance manifest capabilities checked above.
            ensure_writable(dataset.metadata())?;
            // Staged files, indices, the commit, and cleanup must all use the dataset's
            // own object store (see `commit_manifest_overwrite`).
            let storage = dataset.storage(None).await?;

            let source = Self::manifest_projected_stream(&dataset).await?;
            let resolution = make_mutation().conflict_resolution();
            let has_legacy_ids = reader_flags(dataset.metadata())? & FLAG_ESCAPED_OBJECT_IDS == 0;
            let shared = Arc::new(StdMutex::new(ManifestRewriteShared::new(
                make_mutation(),
                has_legacy_ids,
            )));
            let output_stream = Self::manifest_rewrite_output_stream(source, shared.clone());
            // Pin both limits so the overwrite never splits into multiple fragments: the
            // replacement indices map each row to address `(0 << 32) | offset`, valid only
            // for a single fragment with id 0. The row count is bounded below u32::MAX by
            // `ManifestIndexAccumulator::next_row_id`.
            let write_params = WriteParams {
                mode: WriteMode::Overwrite,
                session: self.session.clone(),
                max_rows_per_file: u32::MAX as usize,
                max_bytes_per_file: usize::MAX,
                skip_auto_cleanup: true,
                ..WriteParams::default()
            };

            let transaction = match InsertBuilder::new(dataset.clone())
                .with_params(&write_params)
                .execute_uncommitted_stream(output_stream)
                .await
            {
                Ok(transaction) => transaction,
                Err(err) => {
                    if let Some(stream_err) = Self::take_manifest_rewrite_error(&shared)? {
                        return Err(stream_err);
                    }
                    return Err(convert_lance_commit_error(&err, operation, None));
                }
            };

            let (mutation, index_data) = Self::take_manifest_rewrite_result(&shared)?;

            let Operation::Overwrite {
                fragments, schema, ..
            } = &transaction.operation
            else {
                return Err(NamespaceError::Internal {
                    message: "Manifest rewrite transaction is not an overwrite".to_string(),
                }
                .into());
            };
            // Unique data files this attempt staged. Used to clean up orphans.
            let staged_data_files = fragments
                .iter()
                .flat_map(|fragment| fragment.files.iter())
                .filter(|file| file.base_id.is_none())
                .map(|file| file.path.clone())
                .collect::<HashSet<_>>();

            if !mutation.has_changes {
                self.cleanup_staged_manifest_files(&storage, &staged_data_files, &[])
                    .await;
                return Ok(mutation.result);
            }

            let mut manifest = Self::manifest_from_overwrite_transaction(
                dataset.manifest(),
                schema.clone(),
                fragments,
            );
            // Ordinary IDs retain the old representation. Only require newer
            // clients when a key or dependency actually needs escaping.
            let has_escaped_ids = index_data.object_ids.keys().any(|id| id.contains('%'))
                || index_data
                    .base_objects_values
                    .iter()
                    .flatten()
                    .flatten()
                    .any(|id| id.contains('%'));
            if has_escaped_ids {
                let metadata = &mut manifest.table_metadata;
                let readers = reader_flags(metadata)? | FLAG_ESCAPED_OBJECT_IDS;
                let writers = writer_flags(metadata)? | FLAG_ESCAPED_OBJECT_IDS;
                metadata.insert(READER_FEATURE_FLAGS_KEY.to_string(), readers.to_string());
                metadata.insert(WRITER_FEATURE_FLAGS_KEY.to_string(), writers.to_string());
            }
            if let Err(err) = validate_non_reusable_field_id_transition(
                dataset.manifest(),
                &manifest,
                &transaction.operation,
            ) {
                self.cleanup_staged_manifest_files(&storage, &staged_data_files, &[])
                    .await;
                return Err(err);
            }
            manifest.update_max_field_id();
            let target_version = manifest.version;

            let index_uuids = [Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4()];
            let indices = if build_indices {
                match Self::build_manifest_indices(&dataset, &manifest, index_data, index_uuids)
                    .await
                {
                    Ok(indices) => Some(indices),
                    Err(err) => {
                        self.cleanup_staged_manifest_files(
                            &storage,
                            &staged_data_files,
                            &index_uuids,
                        )
                        .await;
                        return Err(err);
                    }
                }
            } else {
                None
            };
            let staged_index_uuids: &[Uuid] = if build_indices { &index_uuids } else { &[] };
            let transaction_uuid = transaction.uuid.clone();

            let commit_result = self
                .commit_manifest_overwrite(&dataset, &storage, &mut manifest, indices, transaction)
                .await;

            match commit_result {
                Ok(()) => {
                    let _ = self.manifest_dataset.get_refreshed().await;
                    return Ok(mutation.result);
                }
                Err(err) => {
                    // The put may have landed even though the client saw an error (lost
                    // ack). Verify before deleting anything so we never orphan files that a
                    // committed manifest still references.
                    match self
                        .manifest_commit_outcome(&dataset, target_version, &transaction_uuid)
                        .await
                    {
                        ManifestCommitOutcome::Landed => {
                            let _ = self.manifest_dataset.get_refreshed().await;
                            return Ok(mutation.result);
                        }
                        ManifestCommitOutcome::NotLanded => {}
                        ManifestCommitOutcome::Unknown => {
                            let source = match err {
                                CommitError::OtherError(err) => box_error(err),
                                CommitError::CommitConflict => {
                                    "manifest commit reported a conflict but the target version \
                                     could not be read back for verification"
                                        .into()
                                }
                            };
                            return Err(Error::commit_status_unknown_source(
                                target_version,
                                source,
                            ));
                        }
                    }
                    self.cleanup_staged_manifest_files(
                        &storage,
                        &staged_data_files,
                        staged_index_uuids,
                    )
                    .await;
                    match err {
                        CommitError::CommitConflict => {
                            if let Some(output) =
                                self.resolve_manifest_conflict(&resolution).await?
                            {
                                return Ok(output);
                            }
                            if retries >= max_retries {
                                return Err(NamespaceError::ConcurrentModification {
                                    message: format!(
                                        "{}: still conflicting after {} retries",
                                        operation, max_retries
                                    ),
                                }
                                .into());
                            }
                            retries += 1;
                            tokio::time::sleep(std::time::Duration::from_millis(
                                10 * u64::from(retries),
                            ))
                            .await;
                        }
                        CommitError::OtherError(err) => {
                            return Err(convert_lance_commit_error(&err, operation, None));
                        }
                    }
                }
            }
        }
    }

    /// Check if the manifest contains an object with the given ID
    async fn manifest_contains_object(&self, object_id: &str) -> Result<bool> {
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        let Some(object_id) = Self::stored_object_id(object_id, has_escaped_ids) else {
            return Ok(false);
        };
        let escaped_id = object_id.replace('\'', "''");
        let filter = format!("object_id = '{}'", escaped_id);

        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;

        // Project no columns and enable row IDs for count_rows to work
        scanner.project::<&str>(&[]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;

        scanner.with_row_id();

        let count = scanner.count_rows().await.map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to count rows: {:?}", e),
            })
        })?;

        Ok(count > 0)
    }

    /// Query the manifest for a table with the given object ID
    async fn query_manifest_for_table(&self, object_id: &str) -> Result<Option<TableInfo>> {
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        let Some(object_id) = Self::stored_object_id(object_id, has_escaped_ids) else {
            return Ok(None);
        };
        let escaped_id = object_id.replace('\'', "''");
        let filter = format!("object_id = '{}' AND object_type = 'table'", escaped_id);
        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner
            .project(&["object_id", "location", "metadata"])
            .map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to project: {:?}", e),
                })
            })?;
        let batches = Self::execute_scanner(scanner).await?;

        let mut found_result: Option<TableInfo> = None;
        let mut total_rows = 0;

        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }

            total_rows += batch.num_rows();
            if total_rows > 1 {
                return Err(NamespaceError::Internal {
                    message: format!(
                        "Expected exactly 1 table with id '{}', found {}",
                        object_id, total_rows
                    ),
                }
                .into());
            }

            let object_id_array = Self::get_string_column(&batch, "object_id")?;
            let location_array = Self::get_string_column(&batch, "location")?;
            let metadata_array = Self::get_string_column(&batch, "metadata")?;
            let location = location_array.value(0).to_string();
            let metadata = if !metadata_array.is_null(0) {
                let metadata_str = metadata_array.value(0);
                match serde_json::from_str::<HashMap<String, String>>(metadata_str) {
                    Ok(map) => Some(map),
                    Err(e) => {
                        return Err(NamespaceError::Internal {
                            message: format!(
                                "Failed to deserialize metadata for table '{}': {}",
                                object_id, e
                            ),
                        }
                        .into());
                    }
                }
            } else {
                None
            };
            let (namespace, name) = Self::parse_object_id(&Self::canonical_object_id(
                object_id_array.value(0),
                has_escaped_ids,
            ));
            found_result = Some(TableInfo {
                namespace,
                name,
                location,
                metadata,
            });
        }

        Ok(found_result)
    }

    fn serialize_metadata(
        properties: Option<&HashMap<String, String>>,
        object_type: &str,
        object_id: &str,
    ) -> Result<Option<String>> {
        match properties {
            Some(properties) if !properties.is_empty() => {
                serde_json::to_string(properties).map(Some).map_err(|e| {
                    LanceError::from(NamespaceError::Internal {
                        message: format!(
                            "Failed to serialize {} metadata for '{}': {}",
                            object_type, object_id, e
                        ),
                    })
                })
            }
            _ => Ok(None),
        }
    }

    pub(crate) async fn path_has_actual_manifests(
        storage: &Storage,
        table_path: &Path,
    ) -> Result<bool> {
        let versions_path = table_path
            .clone()
            .join(lance_table::io::commit::VERSIONS_DIR);
        // `_versions/` should only contain manifest files, so probing the first entry is enough
        // to distinguish declared-only tables (empty `_versions/`) from created tables.
        Ok(storage
            .list(Some(&versions_path))
            .try_next()
            .await?
            .is_some())
    }

    /// Resolve a relative table location to the storage path that
    /// [`Self::construct_full_uri`] addresses.
    ///
    /// `construct_full_uri` splits on `/` and drops empty segments, and the URL
    /// segment extension also drops `.` and `..` segments. Reproduce the empty and
    /// `.` handling so probes and deletes target the same physical directory as the
    /// writer instead of a percent-encoded single segment (`Path::join`) or an
    /// `EmptySegment` error for accepted inputs like `a//b`. `..` stays rejected to
    /// match `register_table`'s traversal contract rather than silently rewriting
    /// such input. The segments are encoded through the store's provider from the
    /// URI the writer uses, so they name the writer's directory on every store: the
    /// local and cloud providers keep escaped slashes and non-ASCII names literal,
    /// while the in-memory provider percent-encodes them. They are joined to the
    /// base path captured at build time, which a relative root does not follow
    /// when the current directory changes.
    fn join_location(&self, location: &str) -> Result<lance_io::storage::Path> {
        Self::resolve_location(&self.root, &self.base_path, self.session.as_ref(), location)
    }

    fn resolve_location(
        root: &str,
        base_path: &Path,
        session: Option<&Arc<Session>>,
        location: &str,
    ) -> Result<Path> {
        let mut canonical = String::new();
        for segment in location.split('/') {
            if segment.is_empty() || segment == "." {
                continue;
            }
            if segment == ".." {
                return Err(NamespaceError::InvalidInput {
                    message: format!(
                        "Table location must stay within the namespace root, got '{}'",
                        location
                    ),
                }
                .into());
            }
            // The URL parser drops tabs and line breaks, so a segment made of them
            // would resolve to its parent directory.
            if segment.chars().any(char::is_control) {
                return Err(NamespaceError::InvalidInput {
                    message: format!(
                        "Table location must not contain control characters, got {:?}",
                        location
                    ),
                }
                .into());
            }
            if !canonical.is_empty() {
                canonical.push('/');
            }
            canonical.push_str(segment);
        }
        if canonical.is_empty() {
            return Ok(base_path.clone());
        }
        let registry = session
            .map(|session| session.store_registry())
            .unwrap_or_else(|| Arc::new(StorageRegistry::default()));
        match Self::provider_path_under_base(registry, root, base_path, &canonical) {
            Ok(path) => Ok(path),
            Err(_) => Ok(lance_io::storage::Path::parse(format!(
                "{base_path}/{canonical}"
            ))?),
        }
    }

    pub(super) async fn table_storage_path(
        &self,
        table_id: &[String],
    ) -> Result<Option<lance_io::storage::Path>> {
        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);
        let Some(info) = self.query_manifest_for_table(&object_id).boxed().await? else {
            return Ok(None);
        };
        Ok(Some(self.join_location(&info.location)?))
    }

    async fn location_has_actual_manifests(&self, location: &str) -> Result<bool> {
        let path = self.join_location(location)?;
        Self::path_has_actual_manifests(&self.storage, &path).await
    }

    fn drop_guard(&self, object_id: &str, location: &str, table_path: Path) -> DropGuard {
        DropGuard {
            root: self.root.clone(),
            base_path: self.base_path.clone(),
            session: self.session.clone(),
            object_id: object_id.to_string(),
            location: location.to_string(),
            table_path,
        }
    }

    // Validate the recursive delete before removing the manifest row. Registrations
    // can share storage across namespaces, and unsafe aliases must remain available
    // for deregister_table to remove without deleting data.
    pub(crate) async fn validate_drop_location(
        &self,
        object_id: &str,
        location: &str,
    ) -> Result<Path> {
        let table_path = self.join_location(location)?;
        if table_path == self.base_path {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Refusing to drop table '{}': location '{}' resolves to the namespace root",
                    object_id, location
                ),
            }
            .into());
        }

        let catalog_path = self.base_path.clone().join(MANIFEST_TABLE_NAME);
        if table_path.prefix_matches(&catalog_path) || catalog_path.prefix_matches(&table_path) {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Refusing to drop table '{}': location '{}' overlaps namespace catalog '{}'. Use deregister_table to remove only the registration",
                    object_id, location, MANIFEST_TABLE_NAME
                ),
            }
            .into());
        }

        let guard = self.drop_guard(object_id, location, table_path.clone());
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        scanner.filter("object_type = 'table'")?;
        scanner.project(&["object_id", "location"])?;
        let mut stream = scanner.try_into_stream().await?;
        while let Some(batch) = stream.try_next().await? {
            let object_ids = Self::get_string_column(&batch, "object_id")?;
            let locations = Self::get_string_column(&batch, "location")?;
            for row in 0..batch.num_rows() {
                let other_id = Self::required_string_value(object_ids, row, "object_id")?;
                if Self::canonical_object_id(other_id, has_escaped_ids) == object_id {
                    continue;
                }
                let other_location = Self::required_string_value(locations, row, "location")?;
                guard.check(other_id, other_location)?;
            }
        }
        Ok(table_path)
    }

    pub(crate) fn is_not_found_load_error(err: &LanceError) -> bool {
        match err.find_root() {
            LanceError::NotFound { .. } => true,
            LanceError::IO { source, .. } => source
                .downcast_ref::<StorageError>()
                .is_some_and(|source| matches!(source, StorageError::NotFound { .. })),
            LanceError::DatasetNotFound { source, .. } => {
                source
                    .downcast_ref::<LanceError>()
                    .is_some_and(|source| matches!(source, LanceError::NotFound { .. }))
                    || source
                        .downcast_ref::<StorageError>()
                        .is_some_and(|source| matches!(source, StorageError::NotFound { .. }))
            }
            _ => false,
        }
    }

    /// List all table locations in the manifest (for root namespace only)
    /// Returns a set of table locations (e.g., "table_name.lance")
    pub async fn list_manifest_table_locations(&self) -> Result<std::collections::HashSet<String>> {
        let filter = "object_type = 'table' AND NOT contains(object_id, '$')";
        let (mut scanner, _) = self.manifest_scanner().await?;
        scanner.filter(filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project(&["location"]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;

        let batches = Self::execute_scanner(scanner).await?;
        let mut locations = std::collections::HashSet::new();

        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }
            let location_array = Self::get_string_column(&batch, "location")?;
            for i in 0..location_array.len() {
                locations.insert(location_array.value(i).to_string());
            }
        }

        Ok(locations)
    }

    /// List every table registered in the manifest, in the root and in all child
    /// namespaces, as `(table id, location)` pairs.
    ///
    /// When `include_declared` is false, tables whose location has no committed
    /// manifest yet are skipped.
    pub(crate) async fn list_all_manifest_tables(
        &self,
        include_declared: bool,
    ) -> Result<Vec<(Vec<String>, String)>> {
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        scanner.filter("object_type = 'table'").map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project(&["object_id", "location"]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;

        let batches = Self::execute_scanner(scanner).await?;
        let mut entries = Vec::new();
        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }
            let object_id_array = Self::get_string_column(&batch, "object_id")?;
            let location_array = Self::get_string_column(&batch, "location")?;
            for i in 0..batch.num_rows() {
                let (mut id, name) = Self::parse_object_id(&Self::canonical_object_id(
                    object_id_array.value(i),
                    has_escaped_ids,
                ));
                id.push(name);
                entries.push((id, location_array.value(i).to_string()));
            }
        }

        if include_declared {
            return Ok(entries);
        }

        let mut stream = futures::stream::iter(entries.into_iter().map(|entry| async move {
            if self.location_has_actual_manifests(&entry.1).await? {
                Ok::<_, Error>(Some(entry))
            } else {
                Ok::<_, Error>(None)
            }
        }))
        .buffered(DECLARED_FILTER_CONCURRENCY);

        let mut filtered = Vec::new();
        while let Some(result) = stream.next().await {
            if let Some(entry) = result? {
                filtered.push(entry);
            }
        }
        Ok(filtered)
    }

    /// Insert an entry into the manifest table
    async fn insert_into_manifest(
        &self,
        object_id: String,
        object_type: ObjectType,
        location: Option<String>,
    ) -> Result<()> {
        self.insert_into_manifest_with_metadata(
            vec![ManifestEntry {
                object_id,
                object_type,
                location,
                metadata: None,
            }],
            None,
        )
        .await
    }

    /// Insert one or more entries into the manifest table with metadata and base_objects.
    ///
    /// This is the unified entry point for both single and batch inserts.
    /// If any entry already exists (matching object_id), or the parent namespace of any
    /// entry does not, the entire batch fails.
    pub async fn insert_into_manifest_with_metadata(
        &self,
        entries: Vec<ManifestEntry>,
        base_objects: Option<Vec<String>>,
    ) -> Result<()> {
        self.merge_into_manifest_with_metadata(entries, base_objects, WhenMatched::Fail)
            .await
    }

    /// Update entries that are still registered at the given locations. Fails if any of
    /// them is gone or names another location.
    async fn update_in_manifest_with_metadata(
        &self,
        entries: Vec<ManifestEntry>,
        base_objects: Option<Vec<String>>,
    ) -> Result<()> {
        self.merge_into_manifest_with_metadata(entries, base_objects, WhenMatched::UpdateAll)
            .await
    }

    async fn merge_into_manifest_with_metadata(
        &self,
        entries: Vec<ManifestEntry>,
        base_objects: Option<Vec<String>>,
        when_matched: WhenMatched,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }

        self.rewrite_manifest("Failed to overwrite manifest", || {
            UpsertManifestMutation::new(entries.clone(), base_objects.clone(), when_matched.clone())
        })
        .await
    }

    /// Delete an entry from the manifest table
    pub async fn delete_from_manifest(&self, object_id: &str) -> Result<()> {
        self.delete_object_from_manifest(object_id, None, None)
            .await?;
        Ok(())
    }

    /// Delete an entry, or only an entry registered at `location` when one is given.
    /// Returns false if there was no such entry to delete, and an error if `drop_guard`
    /// finds that another table uses its files.
    async fn delete_object_from_manifest(
        &self,
        object_id: &str,
        location: Option<&str>,
        drop_guard: Option<DropGuard>,
    ) -> Result<bool> {
        self.rewrite_manifest("Failed to delete from manifest", || DeleteObjectMutation {
            object_id: object_id.to_string(),
            location: location.map(str::to_string),
            drop_guard: drop_guard.clone(),
            overlap: None,
            deleted: false,
        })
        .await
    }

    /// Move an entry to a new object id in a single manifest commit.
    ///
    /// Fails if `destination` already exists or if the source entry is gone, in both
    /// cases leaving the manifest untouched.
    async fn rename_in_manifest(
        &self,
        source_object_id: &str,
        destination_object_id: String,
    ) -> Result<()> {
        self.rewrite_manifest("Failed to rename in manifest", || {
            RenameObjectMutation::new(source_object_id.to_string(), destination_object_id.clone())
        })
        .await
    }

    /// Register a table in the manifest without creating the physical table (internal helper for migration)
    pub async fn register_table(&self, name: &str, location: String) -> Result<()> {
        let object_id = Self::build_object_id(&[], name);
        if self.manifest_contains_object(&object_id).await? {
            return Err(NamespaceError::Internal {
                message: format!("Table '{}' already exists", name),
            }
            .into());
        }

        self.insert_into_manifest(object_id, ObjectType::Table, Some(location))
            .await
    }

    /// Validate that all levels of a namespace path exist
    async fn validate_namespace_levels_exist(&self, namespace_path: &[String]) -> Result<()> {
        for i in 1..=namespace_path.len() {
            let partial_path = &namespace_path[..i];
            let object_id = Self::str_object_id(partial_path);
            if self
                .query_manifest_for_namespace(&object_id)
                .await?
                .is_none()
            {
                return Err(NamespaceError::NamespaceNotFound {
                    message: format!("parent namespace '{}'", object_id),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Query the manifest for a namespace with the given object ID
    async fn query_manifest_for_namespace(&self, object_id: &str) -> Result<Option<NamespaceInfo>> {
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        let Some(object_id) = Self::stored_object_id(object_id, has_escaped_ids) else {
            return Ok(None);
        };
        let escaped_id = object_id.replace('\'', "''");
        let filter = format!("object_id = '{}' AND object_type = 'namespace'", escaped_id);
        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project(&["object_id", "metadata"]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;
        let batches = Self::execute_scanner(scanner).await?;

        let mut found_result: Option<NamespaceInfo> = None;
        let mut total_rows = 0;

        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }

            total_rows += batch.num_rows();
            if total_rows > 1 {
                return Err(NamespaceError::Internal {
                    message: format!(
                        "Expected exactly 1 namespace with id '{}', found {}",
                        object_id, total_rows
                    ),
                }
                .into());
            }

            let object_id_array = Self::get_string_column(&batch, "object_id")?;
            let metadata_array = Self::get_string_column(&batch, "metadata")?;

            let object_id_str = object_id_array.value(0);
            let metadata = if !metadata_array.is_null(0) {
                let metadata_str = metadata_array.value(0);
                match serde_json::from_str::<HashMap<String, String>>(metadata_str) {
                    Ok(map) => Some(map),
                    Err(e) => {
                        return Err(NamespaceError::Internal {
                            message: format!(
                                "Failed to deserialize metadata for namespace '{}': {}",
                                object_id, e
                            ),
                        }
                        .into());
                    }
                }
            } else {
                None
            };

            let (namespace, name) =
                Self::parse_object_id(&Self::canonical_object_id(object_id_str, has_escaped_ids));
            found_result = Some(NamespaceInfo {
                namespace,
                name,
                metadata,
            });
        }

        Ok(found_result)
    }

    /// Load an existing manifest dataset without creating or migrating it.
    async fn open_manifest_table(
        root: &str,
        storage_options: &Option<HashMap<String, String>>,
        session: Option<Arc<Session>>,
    ) -> Result<DatasetConsistencyWrapper> {
        let manifest_path = format!("{}/{}", root, MANIFEST_TABLE_NAME);
        log::debug!("Attempting to load manifest from {}", manifest_path);
        let store_params = StorageParams {
            storage_options_accessor: storage_options.as_ref().map(|opts| {
                Arc::new(
                    lance_io::storage::StorageOptionsAccessor::with_static_options(opts.clone()),
                )
            }),
            ..Default::default()
        };
        let read_params = ReadParams {
            session,
            store_params: Some(store_params),
            ..Default::default()
        };
        let dataset = DatasetBuilder::from_uri(&manifest_path)
            .with_read_params(read_params)
            .load()
            .await?;
        ensure_readable(dataset.metadata())?;
        Ok(DatasetConsistencyWrapper::new(dataset))
    }

    /// Create or load the manifest dataset, ensuring it has the latest schema setup.
    ///
    /// This function will:
    /// 1. Try to load an existing manifest table
    /// 2. If it exists, check and migrate the schema if needed (e.g., add primary key metadata)
    /// 3. If it doesn't exist, create a new manifest table with the current schema
    async fn ensure_manifest_table_up_to_date(
        root: &str,
        storage_options: &Option<HashMap<String, String>>,
        session: Option<Arc<Session>>,
    ) -> Result<DatasetConsistencyWrapper> {
        let manifest_path = format!("{}/{}", root, MANIFEST_TABLE_NAME);
        log::debug!("Attempting to load manifest from {}", manifest_path);
        let store_params = StorageParams {
            storage_options_accessor: storage_options.as_ref().map(|opts| {
                Arc::new(
                    lance_io::storage::StorageOptionsAccessor::with_static_options(opts.clone()),
                )
            }),
            ..Default::default()
        };
        let read_params = ReadParams {
            session: session.clone(),
            store_params: Some(store_params.clone()),
            ..Default::default()
        };
        let dataset_result = DatasetBuilder::from_uri(&manifest_path)
            .with_read_params(read_params)
            .load()
            .await;
        match dataset_result {
            Ok(mut dataset) => {
                // Reject a manifest written with a reader feature flag this build
                // does not understand before touching it.
                ensure_readable(dataset.metadata())?;

                // Check if the object_id field has primary key metadata, migrate if not
                let needs_pk_migration = dataset
                    .schema()
                    .field("object_id")
                    .map(|f| {
                        !f.metadata
                            .contains_key(LANCE_UNENFORCED_PRIMARY_KEY_POSITION)
                    })
                    .unwrap_or(false);

                if needs_pk_migration {
                    // This legacy migration writes to the manifest, so confirm this
                    // build is allowed to write the current format first.
                    ensure_writable(dataset.metadata())?;
                    log::info!(
                        "Migrating __manifest table to add primary key metadata on object_id"
                    );
                    dataset
                        .update_field_metadata()
                        .update("object_id", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "0")])
                        .map_err(|e| {
                            lance_core::Error::from(NamespaceError::Internal {
                                message: format!(
                                    "Failed to find object_id field for migration: {:?}",
                                    e
                                ),
                            })
                        })?
                        .await
                        .map_err(|e| {
                            lance_core::Error::from(NamespaceError::Internal {
                                message: format!("Failed to migrate primary key metadata: {:?}", e),
                            })
                        })?;
                }

                Ok(DatasetConsistencyWrapper::new(dataset))
            }
            Err(err) if Self::is_not_found_load_error(&err) => {
                log::info!("Creating new manifest table at {}", manifest_path);
                let schema = Self::manifest_schema();
                let empty_batch = RecordBatch::new_empty(schema.clone());
                let reader = RecordBatchIterator::new(vec![Ok(empty_batch)], schema.clone());

                let store_params = StorageParams {
                    storage_options_accessor: storage_options.as_ref().map(|opts| {
                        Arc::new(
                            lance_io::storage::StorageOptionsAccessor::with_static_options(
                                opts.clone(),
                            ),
                        )
                    }),
                    ..Default::default()
                };
                let write_params = WriteParams {
                    session: session.clone(),
                    store_params: Some(store_params),
                    ..Default::default()
                };

                let dataset =
                    Dataset::write(Box::new(reader), &manifest_path, Some(write_params)).await;

                // Handle race condition where another process created the manifest concurrently
                match dataset {
                    Ok(dataset) => {
                        log::info!(
                            "Successfully created manifest table at {}, version={}, uri={}",
                            manifest_path,
                            dataset.version().version,
                            dataset.uri()
                        );
                        Ok(DatasetConsistencyWrapper::new(dataset))
                    }
                    Err(ref e)
                        if matches!(
                            e,
                            LanceError::DatasetAlreadyExists { .. }
                                | LanceError::CommitConflict { .. }
                                | LanceError::IncompatibleTransaction { .. }
                                | LanceError::RetryableCommitConflict { .. }
                        ) =>
                    {
                        // Another process created the manifest concurrently, try to load it
                        log::info!(
                            "Manifest table was created by another process, loading it: {}",
                            manifest_path
                        );
                        let recovery_store_params = StorageParams {
                            storage_options_accessor: storage_options.as_ref().map(|opts| {
                                Arc::new(
                                    lance_io::storage::StorageOptionsAccessor::with_static_options(
                                        opts.clone(),
                                    ),
                                )
                            }),
                            ..Default::default()
                        };
                        let recovery_read_params = ReadParams {
                            session,
                            store_params: Some(recovery_store_params),
                            ..Default::default()
                        };
                        let dataset = DatasetBuilder::from_uri(&manifest_path)
                            .with_read_params(recovery_read_params)
                            .load()
                            .await
                            .map_err(|e| {
                                lance_core::Error::from(NamespaceError::Internal {
                                    message: format!(
                                        "Failed to load manifest dataset after creation conflict: {}",
                                        e
                                    ),
                                })
                            })?;
                        Ok(DatasetConsistencyWrapper::new(dataset))
                    }
                    Err(e) => Err(lance_core::Error::from(NamespaceError::Internal {
                        message: format!("Failed to create manifest dataset: {:?}", e),
                    })),
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Sorts names alphabetically and applies pagination using page_token (start_after) and limit.
    ///
    /// Returns the next page token (last item in this page) if more results exist beyond the limit,
    /// or `None` if this is the last page.
    fn apply_pagination(
        names: &mut Vec<String>,
        page_token: Option<String>,
        limit: Option<i32>,
    ) -> Option<String> {
        names.sort();

        if let Some(start_after) = page_token {
            if let Some(index) = names
                .iter()
                .position(|name| name.as_str() > start_after.as_str())
            {
                names.drain(0..index);
            } else {
                names.clear();
            }
        }

        if let Some(limit) = limit
            && limit >= 0
        {
            let limit = limit as usize;
            if names.len() > limit {
                let next_page_token = if limit > 0 {
                    Some(names[limit - 1].clone())
                } else {
                    None
                };
                names.truncate(limit);
                return next_page_token;
            }
        }

        None
    }
}

#[async_trait]
impl LanceNamespace for ManifestNamespace {
    fn namespace_id(&self) -> String {
        self.root.clone()
    }

    async fn list_tables(&self, request: ListTablesRequest) -> Result<ListTablesResponse> {
        let namespace_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        let Some(prefix) =
            Self::stored_object_id(&Self::str_object_id(namespace_id), has_escaped_ids)
        else {
            return Ok(ListTablesResponse::new(vec![]));
        };
        // Build filter to find tables in this namespace
        let filter = if namespace_id.is_empty() {
            // Root namespace: find tables without a namespace prefix
            "object_type = 'table' AND NOT contains(object_id, '$')".to_string()
        } else {
            // Namespaced: find tables that start with namespace$ but have no additional $
            format!(
                "object_type = 'table' AND starts_with(object_id, '{}{}') AND NOT contains(substring(object_id, {}), '$')",
                prefix.replace('\'', "''"),
                DELIMITER,
                prefix.chars().count() + 2
            )
        };

        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project(&["object_id", "location"]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;

        let batches = Self::execute_scanner(scanner).await?;

        let mut table_entries = Vec::new();
        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }

            let object_id_array = Self::get_string_column(&batch, "object_id")?;
            let location_array = Self::get_string_column(&batch, "location")?;
            for i in 0..batch.num_rows() {
                let object_id = object_id_array.value(i);
                let location = location_array.value(i);
                let (_namespace, name) =
                    Self::parse_object_id(&Self::canonical_object_id(object_id, has_escaped_ids));
                table_entries.push((name, location.to_string()));
            }
        }

        let mut tables: Vec<String> = if request.include_declared.unwrap_or(true) {
            table_entries.into_iter().map(|(name, _)| name).collect()
        } else {
            let mut stream = futures::stream::iter(table_entries.into_iter().map(
                |(name, location)| async move {
                    // `include_declared=false` is an explicit opt-in. We still pay one
                    // `_versions/` probe per table so declared-state is derived from actual
                    // manifests. This is linear in the total number of listed tables, and we do
                    // the probes with bounded concurrency before pagination.
                    if self.location_has_actual_manifests(&location).await? {
                        Ok::<Option<String>, Error>(Some(name))
                    } else {
                        Ok::<Option<String>, Error>(None)
                    }
                },
            ))
            .buffered(DECLARED_FILTER_CONCURRENCY);

            let mut filtered = Vec::new();
            while let Some(result) = stream.next().await {
                if let Some(name) = result? {
                    filtered.push(name);
                }
            }
            filtered
        };

        let next_page_token =
            Self::apply_pagination(&mut tables, request.page_token, request.limit);
        let mut response = ListTablesResponse::new(tables);
        response.page_token = next_page_token;
        Ok(response)
    }

    async fn describe_table(&self, request: DescribeTableRequest) -> Result<DescribeTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let object_id = Self::str_object_id(table_id);
        let table_info = self.query_manifest_for_table(&object_id).boxed().await?;

        // Extract table name and namespace from table_id
        let table_name = table_id.last().cloned().unwrap_or_default();
        let namespace_id: Vec<String> = if table_id.len() > 1 {
            table_id[..table_id.len() - 1].to_vec()
        } else {
            vec![]
        };

        let load_detailed_metadata = request.load_detailed_metadata.unwrap_or(false);
        let should_check_declared =
            load_detailed_metadata || request.check_declared.unwrap_or(false);
        // For backwards compatibility, only skip vending credentials when explicitly set to false
        let vend_credentials = request.vend_credentials.unwrap_or(true);

        let info = table_info.ok_or_else(|| NamespaceError::TableNotFound {
            message: Self::format_table_id(table_id),
        })?;
        let table_uri = Self::construct_full_uri(&self.root, &info.location)?;
        let registered_path;
        let (table_path, is_only_declared) = if should_check_declared {
            registered_path = self.join_location(&info.location)?;
            let materialized =
                Self::path_has_actual_manifests(&self.storage, &registered_path).await?;
            (&registered_path, Some(!materialized))
        } else {
            // Shallow descriptions only validate selectors and never inspect the table path.
            (&self.base_path, None)
        };
        let reader = SnapshotReader {
            table_path,
            storage_options: self.storage_options.as_ref(),
            session: self.session.as_ref(),
        };
        let snapshot = reader
            .describe(&request, &table_name, &table_uri, is_only_declared)
            .await?;
        Ok(DescribeTableResponse {
            table: Some(table_name),
            namespace: Some(namespace_id),
            location: Some(table_uri.clone()),
            table_uri: Some(table_uri),
            storage_options: if vend_credentials {
                self.storage_options.clone()
            } else {
                None
            },
            properties: info.metadata,
            is_only_declared,
            ..snapshot
        })
    }

    async fn table_exists(&self, request: TableExistsRequest) -> Result<()> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let object_id = Self::str_object_id(table_id);
        let exists = self.query_manifest_for_table(&object_id).await?.is_some();
        if exists {
            Ok(())
        } else {
            Err(NamespaceError::TableNotFound {
                message: Self::format_table_id(table_id),
            }
            .into())
        }
    }

    async fn create_table(
        &self,
        request: CreateTableRequest,
        data: Bytes,
    ) -> Result<CreateTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);

        // Reject a table in a namespace that does not exist, matching register_table.
        // Without this the table is written but invisible to namespace listings.
        if !namespace.is_empty() {
            self.validate_namespace_levels_exist(&namespace).await?;
        }

        // Refuse before writing any table data if this build cannot write the
        // manifest, so a refused create leaves no orphaned dataset behind.
        self.ensure_manifest_writable().await?;

        let existing_table = self.query_manifest_for_table(&object_id).await?;
        // Tables and namespaces share object ids. We refuse an id that a
        // namespace holds before we write any data.
        if existing_table.is_none() && self.manifest_contains_object(&object_id).await? {
            return Err(NamespaceError::TableAlreadyExists {
                message: table_name,
            }
            .into());
        }
        let existing_has_manifests = if let Some(existing_table) = &existing_table {
            Some(
                self.location_has_actual_manifests(&existing_table.location)
                    .await?,
            )
        } else {
            None
        };

        if existing_has_manifests == Some(false)
            && request
                .properties
                .as_ref()
                .is_some_and(|properties| !properties.is_empty())
        {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "create_table cannot set properties for already declared table '{}'",
                    object_id
                ),
            }
            .into());
        }

        let create_mode = if existing_has_manifests == Some(false) {
            CreateTableMode::Create
        } else {
            CreateTableMode::parse(request.mode.as_deref())?
        };
        let dir_name = if let Some(existing_table) = &existing_table {
            existing_table.location.clone()
        } else if namespace.is_empty() && self.dir_listing_enabled {
            root_table_dir_name(&table_name)?
        } else {
            Self::generate_dir_name(&object_id)
        };
        let table_uri = Self::construct_full_uri(&self.root, &dir_name)?;
        let overwriting_existing_table =
            existing_has_manifests == Some(true) && create_mode == CreateTableMode::Overwrite;

        if existing_has_manifests == Some(true) {
            match create_mode {
                CreateTableMode::Create => {
                    return Err(NamespaceError::TableAlreadyExists {
                        message: table_name.clone(),
                    }
                    .into());
                }
                CreateTableMode::ExistOk => {
                    let properties = existing_table
                        .as_ref()
                        .and_then(|table| table.metadata.clone());
                    return Ok(CreateTableResponse {
                        location: Some(table_uri),
                        storage_options: self.storage_options.clone(),
                        properties,
                        ..Default::default()
                    });
                }
                CreateTableMode::Overwrite => {}
            }
        }

        // A stream without batches still has a schema and creates an empty table.
        let (reader, _num_rows) =
            DirectoryNamespace::ipc_reader_from_request_data(&data, "create_table")?;

        let mut write_storage_options = self.storage_options.clone().unwrap_or_default();
        if let Some(request_storage_options) = request.storage_options.as_ref() {
            write_storage_options.extend(request_storage_options.clone());
        }

        let store_params = StorageParams {
            storage_options_accessor: (!write_storage_options.is_empty()).then(|| {
                Arc::new(
                    lance_io::storage::StorageOptionsAccessor::with_static_options(
                        write_storage_options,
                    ),
                )
            }),
            ..Default::default()
        };
        let write_params = WriteParams {
            mode: create_mode.write_mode(),
            session: self.session.clone(),
            store_params: Some(store_params),
            ..Default::default()
        };
        let dataset = Dataset::write(reader, &table_uri, Some(write_params))
            .await
            .map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to write dataset: {:?}", e),
                })
            })?;
        let version = dataset.version().version as i64;

        if overwriting_existing_table {
            let metadata =
                Self::serialize_metadata(request.properties.as_ref(), "table", &object_id)?;
            // Adding the entry back after a concurrent rename would leave two names for
            // one directory, and after a drop a name without data.
            self.update_in_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id,
                    object_type: ObjectType::Table,
                    location: Some(dir_name),
                    metadata,
                }],
                None,
            )
            .await?;

            Ok(CreateTableResponse {
                version: Some(version),
                location: Some(table_uri),
                storage_options: self.storage_options.clone(),
                properties: request.properties,
                ..Default::default()
            })
        } else {
            match existing_table {
                Some(existing_table) => Ok(CreateTableResponse {
                    version: Some(version),
                    location: Some(table_uri),
                    storage_options: self.storage_options.clone(),
                    properties: existing_table.metadata,
                    ..Default::default()
                }),
                None => {
                    let metadata =
                        Self::serialize_metadata(request.properties.as_ref(), "table", &object_id)?;
                    // Register in manifest (store dir_name, not full URI)
                    self.insert_into_manifest_with_metadata(
                        vec![ManifestEntry {
                            object_id,
                            object_type: ObjectType::Table,
                            location: Some(dir_name.clone()),
                            metadata,
                        }],
                        None,
                    )
                    .await?;

                    Ok(CreateTableResponse {
                        version: Some(version),
                        location: Some(table_uri),
                        storage_options: self.storage_options.clone(),
                        properties: request.properties,
                        ..Default::default()
                    })
                }
            }
        }
    }

    async fn drop_table(&self, request: DropTableRequest) -> Result<DropTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);

        // Query manifest for table location
        let table_info = self.query_manifest_for_table(&object_id).boxed().await?;

        match table_info {
            Some(info) => {
                let table_path = self
                    .validate_drop_location(&object_id, &info.location)
                    .await?;
                let table_uri = Self::construct_full_uri(&self.root, &info.location)?;

                // Keep the registration if the backend cannot address its directory.
                self.storage
                    .preflight_remove_dir_all(&table_path)
                    .boxed()
                    .await?;
                // The directory belongs to this table only while its entry names it. A
                // concurrent rename moves the entry to another name and a deregister
                // keeps the data, so delete the files only after deleting that entry. The
                // guard also refuses if a table was registered at the location since the
                // check above.
                let guard = self.drop_guard(&object_id, &info.location, table_path.clone());
                if !self
                    .delete_object_from_manifest(&object_id, Some(&info.location), Some(guard))
                    .boxed()
                    .await?
                {
                    return Err(table_changed_error(&object_id));
                }

                // Remove the table directory
                self.storage
                    .remove_dir_all(table_path)
                    .boxed()
                    .await
                    .map_err(|e| {
                        lance_core::Error::from(NamespaceError::Internal {
                            message: format!("Failed to delete table directory: {:?}", e),
                        })
                    })?;

                Ok(DropTableResponse {
                    id: request.id.clone(),
                    location: Some(table_uri),
                    ..Default::default()
                })
            }
            None => Err(NamespaceError::TableNotFound {
                message: table_name.to_string(),
            }
            .into()),
        }
    }

    async fn rename_table(&self, request: RenameTableRequest) -> Result<RenameTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        if request.new_table_name.trim().is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "new_table_name cannot be empty".to_string(),
            }
            .into());
        }

        let (source_namespace, _) = Self::split_object_id(table_id);
        let source_object_id = Self::str_object_id(table_id);

        let source_exists = self
            .query_manifest_for_table(&source_object_id)
            .boxed()
            .await?
            .is_some();
        if !source_exists {
            return Err(NamespaceError::TableNotFound {
                message: Self::format_table_id(table_id),
            }
            .into());
        }

        // Default to the source namespace when no destination namespace is provided.
        let destination_namespace = match request.new_namespace_id.as_ref() {
            Some(namespace) => namespace.clone(),
            None => source_namespace,
        };
        if !destination_namespace.is_empty() {
            self.validate_namespace_levels_exist(&destination_namespace)
                .boxed()
                .await?;
        }

        let destination_object_id =
            Self::build_object_id(&destination_namespace, &request.new_table_name);
        if self
            .manifest_contains_object(&destination_object_id)
            .boxed()
            .await?
        {
            return Err(NamespaceError::TableAlreadyExists {
                message: request.new_table_name.clone(),
            }
            .into());
        }

        // Refuse an unwritable manifest before changing any catalog state.
        self.ensure_manifest_writable().boxed().await?;

        // Moving the row is the whole rename. The source location remains the table's
        // storage, so aliases of the same path stay valid and readers already holding
        // that URI keep working.
        self.rename_in_manifest(&source_object_id, destination_object_id)
            .boxed()
            .await?;

        Ok(RenameTableResponse::new())
    }

    async fn list_namespaces(
        &self,
        request: ListNamespacesRequest,
    ) -> Result<ListNamespacesResponse> {
        let parent_namespace = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        let (mut scanner, has_escaped_ids) = self.manifest_scanner().await?;
        let Some(prefix) =
            Self::stored_object_id(&Self::str_object_id(parent_namespace), has_escaped_ids)
        else {
            return Ok(ListNamespacesResponse::new(vec![]));
        };
        // Build filter to find direct child namespaces
        let filter = if parent_namespace.is_empty() {
            // Root namespace: find all namespaces without a parent
            "object_type = 'namespace' AND NOT contains(object_id, '$')".to_string()
        } else {
            // Non-root: find namespaces that start with parent$ but have no additional $
            format!(
                "object_type = 'namespace' AND starts_with(object_id, '{}{}') AND NOT contains(substring(object_id, {}), '$')",
                prefix.replace('\'', "''"),
                DELIMITER,
                prefix.chars().count() + 2
            )
        };

        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project(&["object_id"]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;

        let batches = Self::execute_scanner(scanner).await?;
        let mut namespaces = Vec::new();

        for batch in batches {
            if batch.num_rows() == 0 {
                continue;
            }

            let object_id_array = Self::get_string_column(&batch, "object_id")?;
            for i in 0..batch.num_rows() {
                let object_id = object_id_array.value(i);
                let (_namespace, name) =
                    Self::parse_object_id(&Self::canonical_object_id(object_id, has_escaped_ids));
                namespaces.push(name);
            }
        }

        let next_page_token =
            Self::apply_pagination(&mut namespaces, request.page_token, request.limit);
        let mut response = ListNamespacesResponse::new(namespaces);
        response.page_token = next_page_token;
        Ok(response)
    }

    async fn describe_namespace(
        &self,
        request: DescribeNamespaceRequest,
    ) -> Result<DescribeNamespaceResponse> {
        let namespace_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        // Root namespace always exists
        if namespace_id.is_empty() {
            #[allow(clippy::needless_update)]
            return Ok(DescribeNamespaceResponse {
                properties: Some(HashMap::new()),
                ..Default::default()
            });
        }

        // Check if namespace exists in manifest
        let object_id = Self::str_object_id(namespace_id);
        let namespace_info = self.query_manifest_for_namespace(&object_id).await?;

        match namespace_info {
            #[allow(clippy::needless_update)]
            Some(info) => Ok(DescribeNamespaceResponse {
                properties: info.metadata,
                ..Default::default()
            }),
            None => Err(NamespaceError::NamespaceNotFound {
                message: object_id.to_string(),
            }
            .into()),
        }
    }

    async fn create_namespace(
        &self,
        request: CreateNamespaceRequest,
    ) -> Result<CreateNamespaceResponse> {
        let namespace_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        // Root namespace always exists and cannot be created
        if namespace_id.is_empty() {
            return Err(NamespaceError::NamespaceAlreadyExists {
                message: "root namespace".to_string(),
            }
            .into());
        }

        let mode = CreateNamespaceMode::parse(request.mode.as_deref())?;

        // Validate parent namespaces exist (but not the namespace being created)
        if namespace_id.len() > 1 {
            self.validate_namespace_levels_exist(&namespace_id[..namespace_id.len() - 1])
                .await?;
        }

        let object_id = Self::str_object_id(namespace_id);
        if self.manifest_contains_object(&object_id).await? {
            return match mode {
                CreateNamespaceMode::Create => Err(NamespaceError::NamespaceAlreadyExists {
                    message: object_id.to_string(),
                }
                .into()),
                // ExistOk keeps the existing namespace and reports its properties. The
                // manifest hit above can also be a table, so require a namespace entry:
                // reporting success for a table would claim a namespace exists where
                // `describe_namespace` then fails.
                CreateNamespaceMode::ExistOk => {
                    let info = self
                        .query_manifest_for_namespace(&object_id)
                        .await?
                        .ok_or_else(|| NamespaceError::NamespaceAlreadyExists {
                            message: format!(
                                "'{}' is already taken by a table, not a namespace",
                                object_id
                            ),
                        })?;
                    Ok(CreateNamespaceResponse {
                        properties: info.metadata,
                        ..Default::default()
                    })
                }
                // Overwrite must drop and recreate the namespace; not supported yet, so
                // fail loudly rather than silently keeping the existing one.
                CreateNamespaceMode::Overwrite => Err(NamespaceError::Unsupported {
                    message: format!(
                        "create_namespace mode 'Overwrite' is not supported for existing namespace '{}'",
                        object_id
                    ),
                }
                .into()),
            };
        }

        let metadata =
            Self::serialize_metadata(request.properties.as_ref(), "namespace", &object_id)?;

        self.insert_into_manifest_with_metadata(
            vec![ManifestEntry {
                object_id,
                object_type: ObjectType::Namespace,
                location: None,
                metadata,
            }],
            None,
        )
        .await?;

        Ok(CreateNamespaceResponse {
            properties: request.properties,
            ..Default::default()
        })
    }

    async fn drop_namespace(&self, request: DropNamespaceRequest) -> Result<DropNamespaceResponse> {
        let namespace_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        // Root namespace always exists and cannot be dropped
        if namespace_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Root namespace cannot be dropped".to_string(),
            }
            .into());
        }

        let mode = DropNamespaceMode::parse(request.mode.as_deref())?;
        let behavior = DropNamespaceBehavior::parse(request.behavior.as_deref())?;

        let object_id = Self::str_object_id(namespace_id);

        // Check if namespace exists. A table's id is not a namespace, and
        // dropping it here would delete the table's entry.
        if self
            .query_manifest_for_namespace(&object_id)
            .boxed()
            .await?
            .is_none()
        {
            // Skip treats a missing namespace as a successful no-op.
            return match mode {
                DropNamespaceMode::Skip => Ok(DropNamespaceResponse::default()),
                DropNamespaceMode::Fail => Err(NamespaceError::NamespaceNotFound {
                    message: object_id.to_string(),
                }
                .into()),
            };
        }

        // Check for child namespaces
        let (mut scanner, has_escaped_ids) = self.manifest_scanner().boxed().await?;
        let Some(stored_id) = Self::stored_object_id(&object_id, has_escaped_ids) else {
            return Err(NamespaceError::NamespaceNotFound { message: object_id }.into());
        };
        let escaped_id = stored_id.replace('\'', "''");
        let prefix = format!("{}{}", escaped_id, DELIMITER);
        let filter = format!("starts_with(object_id, '{}')", prefix);
        scanner.filter(&filter).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to filter: {:?}", e),
            })
        })?;
        scanner.project::<&str>(&[]).map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to project: {:?}", e),
            })
        })?;
        scanner.with_row_id();
        let count = scanner.count_rows().boxed().await.map_err(|e| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!("Failed to count rows: {:?}", e),
            })
        })?;

        if count > 0 {
            // Cascade would drop all children first; not supported yet, so fail loudly
            // instead of silently ignoring the requested behavior.
            return match behavior {
                DropNamespaceBehavior::Restrict => Err(NamespaceError::NamespaceNotEmpty {
                    message: format!("'{}' (contains {} child objects)", object_id, count),
                }
                .into()),
                DropNamespaceBehavior::Cascade => Err(NamespaceError::Unsupported {
                    message: format!(
                        "drop_namespace behavior 'Cascade' is not supported for non-empty namespace '{}' (contains {} child objects)",
                        object_id, count
                    ),
                }
                .into()),
            };
        }

        self.rewrite_manifest("Failed to delete from manifest", || {
            DeleteNamespaceMutation::new(object_id.clone())
        })
        .boxed()
        .await?;

        Ok(DropNamespaceResponse::default())
    }

    async fn namespace_exists(&self, request: NamespaceExistsRequest) -> Result<()> {
        let namespace_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Namespace ID is required".to_string(),
            })
        })?;

        // Root namespace always exists
        if namespace_id.is_empty() {
            return Ok(());
        }

        let object_id = Self::str_object_id(namespace_id);
        if self
            .query_manifest_for_namespace(&object_id)
            .await?
            .is_some()
        {
            Ok(())
        } else {
            Err(NamespaceError::NamespaceNotFound {
                message: object_id.to_string(),
            }
            .into())
        }
    }

    async fn declare_table(&self, request: DeclareTableRequest) -> Result<DeclareTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);

        // Reject a table in a namespace that does not exist, matching register_table.
        // Validating before the reservation marker is written keeps a rejected declare
        // from leaving an orphaned `.lance-reserved` file behind.
        if !namespace.is_empty() {
            self.validate_namespace_levels_exist(&namespace).await?;
        }

        // Tables and namespaces share object ids. We refuse an id that either
        // one holds before we write the marker.
        if self.manifest_contains_object(&object_id).await? {
            return Err(NamespaceError::TableAlreadyExists {
                message: table_name.to_string(),
            }
            .into());
        }

        // Create table location path with hash-based naming
        // When dir_listing_enabled is true and it's a root table, use directory-style naming: {table_name}.lance
        // Otherwise, use hash-based naming: {hash}_{object_id}
        let dir_name = if namespace.is_empty() && self.dir_listing_enabled {
            // Root table with directory listing enabled: use {table_name}.lance
            root_table_dir_name(&table_name)?
        } else {
            // Child namespace table or dir listing disabled: use hash-based naming
            Self::generate_dir_name(&object_id)
        };
        let table_path = self.join_location(&dir_name)?;
        let table_uri = Self::construct_full_uri(&self.root, &dir_name)?;

        // Validate location if provided
        if let Some(req_location) = &request.location {
            let req_location = req_location.trim_end_matches('/');
            if req_location != table_uri {
                return Err(NamespaceError::InvalidInput {
                    message: format!(
                        "Cannot declare table {} at location {}, must be at location {}",
                        table_name, req_location, table_uri
                    ),
                }
                .into());
            }
        }

        self.ensure_manifest_writable().await?;

        // Atomically create the .lance-reserved file to mark the table as declared.
        // Shared with DirectoryNamespace via put_marker_file_atomic (dotfile-safe
        // publication + MarkerFileError::AlreadyExists → TableAlreadyExists).
        let reserved_file_path = table_path.clone().join(".lance-reserved");
        super::put_marker_file_atomic(
            &self.storage,
            &reserved_file_path,
            &format!("table {}", table_name),
        )
        .await
        .map_err(|e| match e {
            super::MarkerFileError::AlreadyExists { .. } => {
                lance_core::Error::from(NamespaceError::TableAlreadyExists {
                    message: table_name.to_string(),
                })
            }
            super::MarkerFileError::Other { message } => {
                lance_core::Error::from(NamespaceError::Internal { message })
            }
        })?;

        let metadata = Self::serialize_metadata(request.properties.as_ref(), "table", &object_id)?;

        // Add entry to manifest marking this as a declared table (store dir_name, not full path)
        self.insert_into_manifest_with_metadata(
            vec![ManifestEntry {
                object_id,
                object_type: ObjectType::Table,
                location: Some(dir_name),
                metadata,
            }],
            None,
        )
        .await?;

        log::info!(
            "Declared table '{}' in manifest at {}",
            table_name,
            table_uri
        );

        // For backwards compatibility, only skip vending credentials when explicitly set to false
        let vend_credentials = request.vend_credentials.unwrap_or(true);
        let storage_options = if vend_credentials {
            self.storage_options.clone()
        } else {
            None
        };

        Ok(DeclareTableResponse {
            location: Some(table_uri),
            storage_options,
            properties: request.properties,
            ..Default::default()
        })
    }

    async fn register_table(&self, request: RegisterTableRequest) -> Result<RegisterTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let location = request.location.clone();

        // Validate that location is a relative path within the root directory
        // We don't allow absolute URIs or paths that escape the root
        if location.contains("://") {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Absolute URIs are not allowed for register_table. Location must be a relative path within the root directory: {}",
                    location
                ),
            }
            .into());
        }

        if location.starts_with('/') {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Absolute paths are not allowed for register_table. Location must be a relative path within the root directory: {}",
                    location
                ),
            }
            .into());
        }

        // Check for path traversal attempts
        if location.contains("..") {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Path traversal is not allowed. Location must be a relative path within the root directory: {}",
                    location
                ),
            }
            .into());
        }

        // Rejects control characters, which would resolve to another directory.
        self.join_location(&location)?;

        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);

        // Validate that parent namespaces exist (if not root)
        if !namespace.is_empty() {
            self.validate_namespace_levels_exist(&namespace).await?;
        }

        // Check if table already exists
        if self.manifest_contains_object(&object_id).await? {
            return Err(NamespaceError::TableAlreadyExists {
                message: object_id.to_string(),
            }
            .into());
        }

        // Register the table with its location in the manifest
        self.insert_into_manifest(object_id, ObjectType::Table, Some(location.clone()))
            .await?;

        Ok(RegisterTableResponse {
            location: Some(location),
            ..Default::default()
        })
    }

    async fn deregister_table(
        &self,
        request: DeregisterTableRequest,
    ) -> Result<DeregisterTableResponse> {
        let table_id = request.id.as_ref().ok_or_else(|| {
            lance_core::Error::from(NamespaceError::InvalidInput {
                message: "Table ID is required".to_string(),
            })
        })?;

        if table_id.is_empty() {
            return Err(NamespaceError::InvalidInput {
                message: "Table ID cannot be empty".to_string(),
            }
            .into());
        }

        let (namespace, table_name) = Self::split_object_id(table_id);
        let object_id = Self::build_object_id(&namespace, &table_name);

        // Get table info before deleting
        let table_info = self.query_manifest_for_table(&object_id).await?;

        let table_uri = match table_info {
            Some(info) => {
                // Delete from manifest only (leave physical data intact)
                self.delete_from_manifest(&object_id).boxed().await?;
                Self::construct_full_uri(&self.root, &info.location)?
            }
            None => {
                return Err(NamespaceError::TableNotFound {
                    message: object_id.to_string(),
                }
                .into());
            }
        };

        Ok(DeregisterTableResponse {
            id: request.id.clone(),
            location: Some(table_uri),
            ..Default::default()
        })
    }

    /// Add columns to a table.
    ///
    /// Converts the API `AddColumnsEntry` (SQL expressions) into Lance's
    /// `NewColumnTransform::SqlExpressions` and delegates to `Dataset::add_columns`.
    async fn alter_table_add_columns(
        &self,
        request: AlterTableAddColumnsRequest,
    ) -> Result<AlterTableAddColumnsResponse> {
        let table_id = request
            .id
            .as_ref()
            .ok_or_else(|| Error::invalid_input_source("Table ID is required".into()))?;

        if table_id.is_empty() {
            return Err(Error::invalid_input_source(
                "Table ID cannot be empty".into(),
            ));
        }

        let object_id = Self::str_object_id(table_id);
        let table_info = self.query_manifest_for_table(&object_id).boxed().await?;

        match table_info {
            Some(info) => {
                let table_uri = Self::construct_full_uri(&self.root, &info.location)?;
                // Use DatasetBuilder with storage options to align with describe_table
                // and to support custom storage backends (e.g. S3 with custom endpoints).
                let mut builder = DatasetBuilder::from_uri(&table_uri);
                if let Some(opts) = &self.storage_options {
                    builder = builder.with_storage_options(opts.clone());
                }
                if let Some(session) = &self.session {
                    builder = builder.with_session(session.clone());
                }
                let mut dataset = builder.load().await.map_err(|e| {
                    Error::io_source(box_error(std::io::Error::other(format!(
                        "Failed to open dataset: {}",
                        e
                    ))))
                })?;

                // Use shared helper to build SQL expressions, ensuring a clear error when expression is missing
                let sql_expressions = super::build_sql_expressions(&request.new_columns)?;

                dataset
                    .add_columns(
                        lance::dataset::NewColumnTransform::SqlExpressions(sql_expressions),
                        None,
                        None,
                    )
                    .await
                    .map_err(|e| {
                        // Surface specific commit/conflict errors (CommitConflict,
                        // RetryableCommitConflict, IncompatibleTransaction, ...) rather than
                        // collapsing every failure into a generic IO error.
                        convert_lance_commit_error(&e, "add_columns", Some(&object_id))
                    })?;

                let version = dataset.version().version as i64;
                Ok(AlterTableAddColumnsResponse::new(version))
            }
            None => Err(NamespaceError::TableNotFound { message: object_id }.into()),
        }
    }

    /// Alter columns in a table (rename, change type, change nullability).
    ///
    /// Converts the API `AlterColumnsEntry` into Lance's `ColumnAlteration`
    /// and delegates to `Dataset::alter_columns`.
    async fn alter_table_alter_columns(
        &self,
        request: AlterTableAlterColumnsRequest,
    ) -> Result<AlterTableAlterColumnsResponse> {
        let table_id = request
            .id
            .as_ref()
            .ok_or_else(|| Error::invalid_input_source("Table ID is required".into()))?;

        if table_id.is_empty() {
            return Err(Error::invalid_input_source(
                "Table ID cannot be empty".into(),
            ));
        }

        let object_id = Self::str_object_id(table_id);
        let table_info = self.query_manifest_for_table(&object_id).boxed().await?;

        match table_info {
            Some(info) => {
                let table_uri = Self::construct_full_uri(&self.root, &info.location)?;
                let mut builder = DatasetBuilder::from_uri(&table_uri);
                if let Some(opts) = &self.storage_options {
                    builder = builder.with_storage_options(opts.clone());
                }
                if let Some(session) = &self.session {
                    builder = builder.with_session(session.clone());
                }
                let mut dataset = builder.load().await.map_err(|e| {
                    Error::io_source(box_error(std::io::Error::other(format!(
                        "Failed to open dataset: {}",
                        e
                    ))))
                })?;

                // Use shared helper to build column alterations, ensuring a clear error when data_type conversion fails
                let alterations = super::build_column_alterations(&request.alterations)?;

                dataset.alter_columns(&alterations).await.map_err(|e| {
                    convert_lance_commit_error(&e, "alter_columns", Some(&object_id))
                })?;

                let version = dataset.version().version as i64;
                Ok(AlterTableAlterColumnsResponse::new(version))
            }
            None => Err(NamespaceError::TableNotFound { message: object_id }.into()),
        }
    }

    /// Drop columns from a table.
    ///
    /// Delegates to `Dataset::drop_columns` with the column names from the request.
    async fn alter_table_drop_columns(
        &self,
        request: AlterTableDropColumnsRequest,
    ) -> Result<AlterTableDropColumnsResponse> {
        let table_id = request
            .id
            .as_ref()
            .ok_or_else(|| Error::invalid_input_source("Table ID is required".into()))?;

        if table_id.is_empty() {
            return Err(Error::invalid_input_source(
                "Table ID cannot be empty".into(),
            ));
        }

        let object_id = Self::str_object_id(table_id);
        let table_info = self.query_manifest_for_table(&object_id).boxed().await?;

        match table_info {
            Some(info) => {
                let table_uri = Self::construct_full_uri(&self.root, &info.location)?;
                let mut builder = DatasetBuilder::from_uri(&table_uri);
                if let Some(opts) = &self.storage_options {
                    builder = builder.with_storage_options(opts.clone());
                }
                if let Some(session) = &self.session {
                    builder = builder.with_session(session.clone());
                }
                let mut dataset = builder.load().await.map_err(|e| {
                    Error::io_source(box_error(std::io::Error::other(format!(
                        "Failed to open dataset: {}",
                        e
                    ))))
                })?;

                let columns: Vec<&str> = request.columns.iter().map(|s| s.as_str()).collect();
                dataset.drop_columns(&columns).await.map_err(|e| {
                    convert_lance_commit_error(&e, "drop_columns", Some(&object_id))
                })?;

                let version = dataset.version().version as i64;
                Ok(AlterTableDropColumnsResponse::new(version))
            }
            None => Err(NamespaceError::TableNotFound { message: object_id }.into()),
        }
    }
}

/// The directory of a root table in a listed namespace, `{table_name}.lance`.
///
/// The name must be one literal path segment, or the table would resolve to
/// another table's directory or to one outside the namespace root.
pub(crate) fn root_table_dir_name(table_name: &str) -> Result<String> {
    if table_name.contains(['/', '\\']) || table_name.chars().any(char::is_control) {
        return Err(NamespaceError::InvalidInput {
            message: format!(
                "Table name {table_name:?} must not contain '/', '\\' or control characters"
            ),
        }
        .into());
    }
    Ok(format!("{table_name}.lance"))
}

#[cfg(test)]
mod tests {
    use super::{
        BASE_OBJECTS_INDEX_NAME, ConflictResolution, CopyOnWriteMutation,
        DatasetConsistencyWrapper, DeleteObjectMutation, FLAG_ESCAPED_OBJECT_IDS, LANCE_DATA_DIR,
        LANCE_INDICES_DIR, MANIFEST_TABLE_NAME, ManifestBatchBuilder, ManifestCommitOutcome,
        ManifestEntry, ManifestIndexAccumulator, ManifestNamespace, ManifestOutputRow,
        ManifestRowValue, ManifestStreamMutation, OBJECT_ID_INDEX_NAME, OBJECT_TYPE_INDEX_NAME,
        ObjectType, has_auto_cleanup_config,
    };
    use crate::{DirectoryNamespace, DirectoryNamespaceBuilder};
    use arrow::array::record_batch;
    use arrow::datatypes::DataType;
    use bytes::Bytes;
    use futures::StreamExt;
    use lance::Dataset;
    use lance::dataset::builder::DatasetBuilder;
    use lance::dataset::cleanup::CleanupPolicyBuilder;
    use lance::dataset::{WriteMode, WriteParams};
    use lance::index::DatasetIndexExt;
    use lance::session::Session;
    use lance_core::utils::tempfile::TempStdDir;
    use lance_io::storage::Path;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{Storage, StorageParams, StorageRegistry};
    use lance_namespace::LanceNamespace;
    use lance_namespace::error::NamespaceError;
    use lance_namespace::models::{
        CreateNamespaceRequest, CreateTableRequest, DeclareTableRequest, DeregisterTableRequest,
        DescribeTableRequest, DropNamespaceRequest, DropTableRequest, ListTablesRequest,
        RegisterTableRequest, RenameTableRequest, TableExistsRequest,
    };
    use lance_table::feature_flags::FLAG_UNKNOWN;
    use lance_table::format::{
        Fragment, IndexMetadata, Manifest, Transaction as ManifestTransaction,
    };
    use lance_table::io::commit::{
        CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
        RenameCommitHandler,
    };
    use rstest::rstest;
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use tokio::sync::oneshot;
    use tokio::time::timeout;

    async fn create_manifest_namespace(
        root: &str,
        inline_optimization_enabled: bool,
    ) -> ManifestNamespace {
        create_manifest_namespace_with_retries(root, inline_optimization_enabled, None).await
    }

    async fn create_manifest_namespace_with_retries(
        root: &str,
        inline_optimization_enabled: bool,
        commit_retries: Option<u32>,
    ) -> ManifestNamespace {
        let (storage, base_path) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            root,
            &StorageParams::default(),
        )
        .await
        .unwrap();
        ManifestNamespace::from_directory(
            root.to_string(),
            None,
            None,
            storage,
            base_path,
            true,
            inline_optimization_enabled,
            commit_retries,
        )
        .await
        .unwrap()
    }

    /// A relative root resolves against the current directory each time it is
    /// read. Pointing `root` at another relative path after the build stands in
    /// for a change of directory: the location that drop validates and deletes
    /// must stay under the base path captured when the namespace was built.
    #[tokio::test]
    async fn test_join_location_stays_under_build_time_base_path() {
        let temp_dir = TempStdDir::default();
        let mut namespace = create_manifest_namespace(temp_dir.to_str().unwrap(), false).await;
        let base_path = namespace.base_path.clone();
        namespace.root = "elsewhere/catalog".to_string();

        assert_eq!(
            namespace.join_location("ns/./t[1].lance").unwrap(),
            Path::parse(format!("{base_path}/ns/t[1].lance")).unwrap()
        );
    }

    #[tokio::test]
    async fn test_manifest_rewrite_uses_dataset_provider_commit_policy() {
        let root = "cos://catalog";
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("cos", Arc::new(MemoryStoreProvider));
        let session = Arc::new(Session::new(0, 0, registry));
        let (namespace_store, base_path) = Storage::from_uri("memory://catalog").await.unwrap();
        let namespace = ManifestNamespace::from_directory(
            root.to_string(),
            None,
            Some(session.clone()),
            namespace_store.clone(),
            base_path,
            false,
            false,
            None,
        )
        .await
        .unwrap();
        let dataset = namespace.manifest_dataset.get().await.unwrap().clone();
        assert!(!Arc::ptr_eq(
            &namespace_store,
            &dataset.storage(None).await.unwrap()
        ));

        namespace
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();
        let reopened = DatasetBuilder::from_uri(format!("{root}/{MANIFEST_TABLE_NAME}"))
            .with_session(session)
            .load()
            .await
            .unwrap();
        assert_eq!(reopened.version().version, dataset.version().version + 1);
        assert_eq!(reopened.count_rows(None).await.unwrap(), 1);
        assert!(namespace.manifest_contains_object("table").await.unwrap());
    }

    struct CommitConflictAfterRewriteMutation {
        root: String,
        conflict_object_id: String,
    }

    impl ManifestStreamMutation for CommitConflictAfterRewriteMutation {
        type Output = ();

        fn process_existing_row(
            &mut self,
            row: ManifestRowValue,
            output: &mut ManifestBatchBuilder,
            index_data: &mut ManifestIndexAccumulator,
        ) -> lance_core::Result<()> {
            output.append(
                index_data,
                ManifestOutputRow {
                    object_id: &row.object_id,
                    object_type: row.object_type,
                    location: row.location.as_deref(),
                    metadata: row.metadata.as_deref(),
                    base_objects: row.base_objects.as_deref(),
                },
            )
        }

        fn append_rows(
            &mut self,
            output: &mut ManifestBatchBuilder,
            index_data: &mut ManifestIndexAccumulator,
        ) -> lance_core::Result<()> {
            output.append(
                index_data,
                ManifestOutputRow {
                    object_id: "attempted_table",
                    object_type: ObjectType::Table,
                    location: Some("attempted_table.lance"),
                    metadata: None,
                    base_objects: None,
                },
            )
        }

        fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
            let root = self.root.clone();
            let object_id = self.conflict_object_id.clone();
            std::thread::spawn(move || {
                let runtime = tokio::runtime::Runtime::new().unwrap();
                runtime.block_on(async move {
                    let writer = create_manifest_namespace(&root, false).await;
                    writer
                        .insert_into_manifest_with_metadata(
                            vec![ManifestEntry {
                                object_id,
                                object_type: ObjectType::Table,
                                location: Some("conflicting_table.lance".to_string()),
                                metadata: None,
                            }],
                            None,
                        )
                        .await
                        .unwrap();
                });
            })
            .join()
            .unwrap();
            CopyOnWriteMutation::updated(())
        }
    }

    /// A delete mutation that, during staging, has a concurrent writer delete the same
    /// object and commit first, so our own commit hits a conflict while the object is
    /// already gone — exercising `ConflictResolution::SucceedIfAbsent`.
    struct ConcurrentDeleteBeforeCommitMutation {
        inner: DeleteObjectMutation,
        root: String,
        target: String,
    }

    impl ManifestStreamMutation for ConcurrentDeleteBeforeCommitMutation {
        type Output = bool;

        fn process_existing_row(
            &mut self,
            row: ManifestRowValue,
            output: &mut ManifestBatchBuilder,
            index_data: &mut ManifestIndexAccumulator,
        ) -> lance_core::Result<()> {
            self.inner.process_existing_row(row, output, index_data)
        }

        fn append_rows(
            &mut self,
            output: &mut ManifestBatchBuilder,
            index_data: &mut ManifestIndexAccumulator,
        ) -> lance_core::Result<()> {
            self.inner.append_rows(output, index_data)
        }

        fn finish(&self) -> CopyOnWriteMutation<Self::Output> {
            let root = self.root.clone();
            let target = self.target.clone();
            std::thread::spawn(move || {
                let runtime = tokio::runtime::Runtime::new().unwrap();
                runtime.block_on(async move {
                    let writer = create_manifest_namespace(&root, false).await;
                    writer.delete_from_manifest(&target).await.unwrap();
                });
            })
            .join()
            .unwrap();
            self.inner.finish()
        }

        fn conflict_resolution(&self) -> ConflictResolution<Self::Output> {
            ConflictResolution::SucceedIfAbsent {
                object_id: self.target.clone(),
                output: false,
            }
        }
    }

    async fn manifest_base_objects(
        manifest_ns: &ManifestNamespace,
    ) -> HashMap<String, Option<Vec<String>>> {
        let (mut scanner, _) = manifest_ns.manifest_scanner().await.unwrap();
        scanner.project(&["object_id", "base_objects"]).unwrap();
        let batches = ManifestNamespace::execute_scanner(scanner).await.unwrap();
        let mut rows = HashMap::new();
        for batch in batches {
            let object_ids = ManifestNamespace::get_string_column(&batch, "object_id").unwrap();
            let base_objects = ManifestNamespace::base_objects_column_values(&batch).unwrap();
            for (row, value) in base_objects.into_iter().enumerate() {
                rows.insert(object_ids.value(row).to_string(), value);
            }
        }
        rows
    }

    async fn manifest_data_paths(manifest_ns: &ManifestNamespace) -> HashSet<String> {
        let data_dir = manifest_ns
            .base_path
            .clone()
            .join(MANIFEST_TABLE_NAME)
            .join(LANCE_DATA_DIR);
        let mut stream = manifest_ns.storage.list(Some(&data_dir));
        let mut paths = HashSet::new();
        while let Some(meta) = stream.next().await.transpose().unwrap() {
            paths.insert(meta.location.to_string());
        }
        paths
    }

    async fn manifest_index_paths(manifest_ns: &ManifestNamespace) -> HashSet<String> {
        let index_dir = manifest_ns
            .base_path
            .clone()
            .join(MANIFEST_TABLE_NAME)
            .join(LANCE_INDICES_DIR);
        let mut stream = manifest_ns.storage.list(Some(&index_dir));
        let mut paths = HashSet::new();
        while let Some(meta) = stream.next().await.transpose().unwrap() {
            paths.insert(meta.location.to_string());
        }
        paths
    }

    fn create_test_ipc_data() -> Vec<u8> {
        use arrow::array::{Int32Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::ipc::writer::StreamWriter;
        use arrow::record_batch::RecordBatch;
        use std::sync::Arc;

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .unwrap();

        let mut buffer = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut buffer, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        buffer
    }

    #[rstest]
    #[case::root_literal(&["a$b"], &["a", "b"])]
    #[case::root_nested(&["a", "b"], &["a$b"])]
    #[case::deep_literal(&["a", "b$c"], &["a", "b", "c"])]
    #[case::deep_nested(&["a", "b", "c"], &["a", "b$c"])]
    #[case::percent(&["a%24b"], &["a$b"])]
    #[tokio::test]
    async fn test_manifest_id_collision(
        #[case] existing: &[&str],
        #[case] missing: &[&str],
        #[values("describe", "drop", "deregister")] operation: &str,
        #[values(true, false)] inline_optimization: bool,
        #[values(true, false)] dir_listing: bool,
    ) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let ns = DirectoryNamespaceBuilder::new(root)
            .dir_listing_enabled(dir_listing)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();
        let existing: Vec<String> = existing.iter().map(|s| s.to_string()).collect();
        let missing: Vec<String> = missing.iter().map(|s| s.to_string()).collect();
        for level in 1..existing.len() {
            let mut request = CreateNamespaceRequest::new();
            request.id = Some(existing[..level].to_vec());
            ns.create_namespace(request).await.unwrap();
        }
        let mut request = CreateTableRequest::new();
        request.id = Some(existing.clone());
        let location = ns
            .create_table(request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap()
            .location
            .unwrap();
        let data = create_test_ipc_data();
        let reader =
            arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(data), None).unwrap();
        lance::Dataset::write(
            Box::new(reader),
            &location,
            Some(lance::dataset::WriteParams {
                mode: lance::dataset::WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let result = match operation {
            "describe" => {
                let mut request = DescribeTableRequest::new();
                request.id = Some(missing.clone());
                ns.describe_table(request).await.map(|_| ())
            }
            "drop" => {
                let mut request = DropTableRequest::new();
                request.id = Some(missing.clone());
                ns.drop_table(request).await.map(|_| ())
            }
            "deregister" => {
                let mut request = DeregisterTableRequest::new();
                request.id = Some(missing.clone());
                ns.deregister_table(request).await.map(|_| ())
            }
            _ => unreachable!(),
        };
        let error = result.expect_err("a distinct ID must not select the existing table");
        assert!(matches!(
            error,
            lance_core::Error::Namespace { ref source, .. }
                if matches!(source.downcast_ref(), Some(lance_namespace::error::NamespaceError::TableNotFound { .. }))
        ));
        assert!(error.to_string().contains("Table not found"));

        for level in 1..missing.len() {
            let mut request = CreateNamespaceRequest::new();
            request.id = Some(missing[..level].to_vec());
            request.mode = Some("ExistOk".to_string());
            ns.create_namespace(request).await.unwrap();
        }
        let mut request = CreateTableRequest::new();
        request.id = Some(missing.clone());
        let other_location = ns
            .create_table(request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap()
            .location
            .unwrap();
        assert_ne!(location, other_location);
        let mut request = DropTableRequest::new();
        request.id = Some(missing);
        ns.drop_table(request).await.unwrap();
        assert!(lance::Dataset::open(&other_location).await.is_err());

        let reopened = DirectoryNamespaceBuilder::new(root)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut request = DescribeTableRequest::new();
        request.id = Some(existing);
        assert_eq!(
            reopened.describe_table(request).await.unwrap().location,
            Some(location.clone())
        );
        let dataset = lance::Dataset::open(&location).await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
    }

    #[rstest]
    #[case::plain(&["a", "b"])]
    #[case::dollar(&["a$b"])]
    #[case::deep(&["a", "b$c", "d"])]
    #[case::percent(&["%24", "%25", "%2524"])]
    #[case::unicode(&["é'甲$%", "$leaf$"])]
    #[test]
    fn test_manifest_object_id_roundtrip(#[case] id: &[&str]) {
        let id: Vec<String> = id.iter().map(|part| part.to_string()).collect();
        let encoded = ManifestNamespace::str_object_id(&id);
        let (namespace, name) = ManifestNamespace::parse_object_id(&encoded);
        assert_eq!([namespace, vec![name]].concat(), id);
        assert_eq!(encoded.matches('$').count(), id.len() - 1);
        assert_eq!(
            ManifestNamespace::build_object_id(&id[..id.len() - 1], id.last().unwrap()),
            encoded
        );
    }

    #[rstest]
    #[case::dollar("a$b")]
    #[case::percent("a%24b")]
    #[case::unicode("é'甲$%")]
    #[tokio::test]
    async fn test_manifest_namespace_ids_are_distinct(#[case] name: &str) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let ns = DirectoryNamespaceBuilder::new(root).build().await.unwrap();
        let literal = vec![name.to_string()];
        let nested = vec!["a".to_string(), "b".to_string()];
        for id in [vec!["a".to_string()], nested.clone(), literal.clone()] {
            let mut request = CreateNamespaceRequest::new();
            request.id = Some(id);
            ns.create_namespace(request).await.unwrap();
        }
        let mut request = lance_namespace::models::ListNamespacesRequest::new();
        request.id = Some(vec![]);
        assert_eq!(
            ns.list_namespaces(request).await.unwrap().namespaces,
            vec!["a", name]
        );
        for parent in [&literal, &nested] {
            let mut child = parent.clone();
            child.push("child$%".to_string());
            let mut request = CreateNamespaceRequest::new();
            request.id = Some(child.clone());
            ns.create_namespace(request).await.unwrap();
            let mut table = parent.clone();
            table.push("table$%".to_string());
            let mut request = DeclareTableRequest::new();
            request.id = Some(table.clone());
            ns.declare_table(request).await.unwrap();

            let mut request = lance_namespace::models::ListNamespacesRequest::new();
            request.id = Some(parent.clone());
            assert_eq!(
                ns.list_namespaces(request).await.unwrap().namespaces,
                vec!["child$%"]
            );
            let mut request = ListTablesRequest::new();
            request.id = Some(parent.clone());
            assert_eq!(
                ns.list_tables(request).await.unwrap().tables,
                vec!["table$%"]
            );

            let mut request = lance_namespace::models::DropNamespaceRequest::new();
            request.id = Some(parent.clone());
            let error = ns.drop_namespace(request).await.unwrap_err();
            assert!(
                matches!(error, lance_core::Error::Namespace { ref source, .. }
                if matches!(source.downcast_ref(), Some(lance_namespace::error::NamespaceError::NamespaceNotEmpty { .. })))
            );
            assert!(error.to_string().contains("contains 2 child objects"));

            let mut request = DeregisterTableRequest::new();
            request.id = Some(table);
            ns.deregister_table(request).await.unwrap();
            let mut request = lance_namespace::models::DropNamespaceRequest::new();
            request.id = Some(child);
            ns.drop_namespace(request).await.unwrap();
            let mut request = lance_namespace::models::DropNamespaceRequest::new();
            request.id = Some(parent.clone());
            ns.drop_namespace(request).await.unwrap();
        }
    }

    #[rstest]
    #[case::literal(&["a$b"], &["a", "b"])]
    #[case::nested(&["a", "b"], &["a$b"])]
    #[case::deep_literal(&["a", "b$c"], &["a", "b", "c"])]
    #[case::deep_nested(&["a", "b", "c"], &["a", "b$c"])]
    #[tokio::test]
    async fn test_manifest_namespace_id_collision(
        #[case] existing: &[&str],
        #[case] missing: &[&str],
    ) {
        let temp_dir = TempStdDir::default();
        let ns = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
            .build()
            .await
            .unwrap();
        let existing: Vec<String> = existing.iter().map(|s| s.to_string()).collect();
        let missing: Vec<String> = missing.iter().map(|s| s.to_string()).collect();
        for level in 1..=existing.len() {
            let mut request = CreateNamespaceRequest::new();
            request.id = Some(existing[..level].to_vec());
            ns.create_namespace(request).await.unwrap();
        }
        let mut request = lance_namespace::models::DescribeNamespaceRequest::new();
        request.id = Some(missing.clone());
        let describe = ns.describe_namespace(request).await.map(|_| ());
        let mut request = lance_namespace::models::NamespaceExistsRequest::new();
        request.id = Some(missing.clone());
        let exists = ns.namespace_exists(request).await;
        let mut request = lance_namespace::models::DropNamespaceRequest::new();
        request.id = Some(missing);
        let drop = ns.drop_namespace(request).await.map(|_| ());
        for result in [describe, exists, drop] {
            let error = result.unwrap_err();
            assert!(
                matches!(error, lance_core::Error::Namespace { ref source, .. }
                if matches!(source.downcast_ref(), Some(lance_namespace::error::NamespaceError::NamespaceNotFound { .. })))
            );
            assert!(error.to_string().contains("Namespace not found"));
        }
        let mut request = lance_namespace::models::NamespaceExistsRequest::new();
        request.id = Some(existing);
        ns.namespace_exists(request).await.unwrap();
    }

    /// Open the `__manifest` dataset directly and set a table-metadata key,
    /// simulating a future Lance client that persisted a feature flag.
    async fn set_manifest_table_metadata(temp_path: &str, key: &str, value: &str) {
        use lance::dataset::builder::DatasetBuilder;
        let mut ds = DatasetBuilder::from_uri(format!("{}/{}", temp_path, MANIFEST_TABLE_NAME))
            .load()
            .await
            .unwrap();
        ds.update_metadata([(key, value)]).await.unwrap();
    }

    async fn create_namespace_with_one_table(temp_path: &str) {
        let ns = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .unwrap();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["t1".to_string()]);
        ns.create_table(create_request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();
    }

    /// The encoding and its capability flags are published in the same rewrite.
    #[rstest]
    #[case::plain("t1", 0)]
    #[case::dollar("a$b", FLAG_ESCAPED_OBJECT_IDS)]
    #[case::percent("a%24b", FLAG_ESCAPED_OBJECT_IDS)]
    #[tokio::test]
    async fn test_manifest_rewrite_sets_escaped_id_flags(#[case] name: &str, #[case] flags: u64) {
        use lance::dataset::builder::DatasetBuilder;
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let ns = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .unwrap();
        create_manifest_only_table(&ns, name).await;

        let ds = DatasetBuilder::from_uri(format!("{}/{}", temp_path, MANIFEST_TABLE_NAME))
            .load()
            .await
            .unwrap();
        assert_eq!(super::reader_flags(ds.metadata()).unwrap(), flags);
        assert_eq!(super::writer_flags(ds.metadata()).unwrap(), flags);
    }

    /// An unknown reader feature flag must block opening the catalog with a clear
    /// "please upgrade" error rather than silently degrading to directory listing.
    #[tokio::test]
    async fn test_unknown_reader_flag_blocks_access() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        create_namespace_with_one_table(temp_path).await;
        set_manifest_table_metadata(
            temp_path,
            crate::dir::manifest_feature_flags::READER_FEATURE_FLAGS_KEY,
            "2",
        )
        .await;

        let err = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .expect_err("opening a manifest with an unknown reader flag should fail");
        assert!(
            err.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {err}"
        );
    }

    /// An unknown writer feature flag must still allow reads but block writes.
    #[tokio::test]
    async fn test_unknown_writer_flag_blocks_writes_but_allows_reads() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        create_namespace_with_one_table(temp_path).await;
        set_manifest_table_metadata(
            temp_path,
            crate::dir::manifest_feature_flags::WRITER_FEATURE_FLAGS_KEY,
            "2",
        )
        .await;

        let ns = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .expect("reads should still be allowed with only a writer flag set");
        let mut list_request = ListTablesRequest::new();
        list_request.id = Some(vec![]);
        assert_eq!(ns.list_tables(list_request).await.unwrap().tables.len(), 1);

        // A refused write must not leave an orphaned table dataset behind.
        let entries_before = dir_entry_names(temp_path);
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["t2".to_string()]);
        let err = ns
            .create_table(create_request, Bytes::from(create_test_ipc_data()))
            .await
            .expect_err("writing through an unknown writer flag should fail");
        assert!(
            err.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {err}"
        );
        assert_eq!(
            entries_before,
            dir_entry_names(temp_path),
            "a refused create_table must not create an orphaned table directory"
        );

        // Mutations that go straight through rewrite_manifest (no early
        // create_table check) must also be refused: an insert (create_namespace)
        // and a delete (drop_table). This proves the writer check is enforced at
        // the single copy-on-write chokepoint, not just on the create_table path.
        let mut create_ns = CreateNamespaceRequest::new();
        create_ns.id = Some(vec!["ns1".to_string()]);
        let err = ns
            .create_namespace(create_ns)
            .await
            .expect_err("create_namespace through an unknown writer flag should fail");
        assert!(
            err.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {err}"
        );

        let mut drop_request = DropTableRequest::new();
        drop_request.id = Some(vec!["t1".to_string()]);
        let err = ns
            .drop_table(drop_request)
            .await
            .expect_err("drop_table through an unknown writer flag should fail");
        assert!(
            err.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {err}"
        );
    }

    fn dir_entry_names(path: &str) -> std::collections::BTreeSet<String> {
        std::fs::read_dir(path)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    async fn create_manifest_only_table(ns: &DirectoryNamespace, name: &str) {
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec![name.to_string()]);
        ns.create_table(create_request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();
    }

    fn copy_test_data_to_tmp(table_path: &str) -> std::io::Result<TempStdDir> {
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data")
            .join(table_path);
        let temp_dir = TempStdDir::default();
        let mut directories = vec![(source, temp_dir.to_path_buf())];
        while let Some((source, destination)) = directories.pop() {
            std::fs::create_dir_all(&destination)?;
            for entry in std::fs::read_dir(source)? {
                let entry = entry?;
                let target = destination.join(entry.file_name());
                if entry.file_type()?.is_dir() {
                    directories.push((entry.path(), target));
                } else {
                    std::fs::copy(entry.path(), target)?;
                }
            }
        }
        Ok(temp_dir)
    }

    #[rstest]
    #[case::plain(&["t1"])]
    #[case::percent(&["t%24%25"])]
    #[case::nested(&["a", "b"])]
    #[tokio::test]
    async fn test_manifest_escaped_ids_upgrade(#[case] id: &[&str]) {
        let temp_dir = copy_test_data_to_tmp("v6.0.1/dir_manifest/namespace").unwrap();
        let root = temp_dir.to_str().unwrap();
        let manifest_uri = format!("{root}/{MANIFEST_TABLE_NAME}");
        let dataset = DatasetBuilder::from_uri(&manifest_uri)
            .load()
            .await
            .unwrap();
        assert_eq!(super::reader_flags(dataset.metadata()).unwrap(), 0);
        let id: Vec<String> = id.iter().map(|s| s.to_string()).collect();
        let name = id.last().unwrap();
        let raw_id = id.join("$");
        // Extend the released fixture with a literal percent escape. It must
        // retain its name when the first catalog mutation upgrades its keys.
        let mut update = lance::dataset::UpdateBuilder::new(Arc::new(dataset));
        update = update.set("object_id", &format!("'{raw_id}'")).unwrap();
        update = update
            .set("base_objects", &format!("['{raw_id}']"))
            .unwrap();
        update.build().unwrap().execute().await.unwrap();

        let reader = DirectoryNamespaceBuilder::new(root)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let writer = DirectoryNamespaceBuilder::new(root)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut request = DescribeTableRequest::new();
        request.id = Some(id.clone());
        let original = reader.describe_table(request.clone()).await.unwrap();
        let mut list = ListTablesRequest::new();
        list.id = Some(id[..id.len() - 1].to_vec());
        assert_eq!(
            reader.list_tables(list.clone()).await.unwrap().tables,
            vec![name.clone()]
        );

        if id.len() > 1 {
            let mut request = DropTableRequest::new();
            request.id = Some(vec![raw_id.clone()]);
            let error = reader.drop_table(request).await.unwrap_err();
            assert!(error.to_string().contains("Table not found"));
        }

        create_manifest_only_table(&writer, "a$b").await;
        assert_eq!(
            reader.describe_table(request).await.unwrap().location,
            original.location
        );
        let expected = if id.len() == 1 {
            vec!["a$b".to_string(), name.clone()]
        } else {
            vec![name.clone()]
        };
        assert_eq!(reader.list_tables(list).await.unwrap().tables, expected);
        let manifest_ns = create_manifest_namespace(root, true).await;
        let canonical_id = ManifestNamespace::str_object_id(&id);
        assert_eq!(
            manifest_base_objects(&manifest_ns).await[&canonical_id],
            Some(vec![canonical_id.clone()])
        );
        let dataset = DatasetBuilder::from_uri(&manifest_uri)
            .load()
            .await
            .unwrap();
        assert_eq!(
            super::reader_flags(dataset.metadata()).unwrap(),
            super::FLAG_ESCAPED_OBJECT_IDS
        );
        assert_eq!(
            super::writer_flags(dataset.metadata()).unwrap(),
            super::FLAG_ESCAPED_OBJECT_IDS
        );
        let original = lance::Dataset::open(original.location.as_ref().unwrap())
            .await
            .unwrap();
        assert_eq!(original.count_rows(None).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn test_manifest_drop_legacy_percent_id() {
        let temp_dir = copy_test_data_to_tmp("v6.0.1/dir_manifest/namespace").unwrap();
        let root = temp_dir.to_str().unwrap();
        let manifest_uri = format!("{root}/{MANIFEST_TABLE_NAME}");
        let dataset = DatasetBuilder::from_uri(&manifest_uri)
            .load()
            .await
            .unwrap();
        let mut update = lance::dataset::UpdateBuilder::new(Arc::new(dataset));
        update = update.set("object_id", "'a%24b'").unwrap();
        update = update.set("base_objects", "['a%24b']").unwrap();
        update.build().unwrap().execute().await.unwrap();

        let namespace = DirectoryNamespaceBuilder::new(root)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["a%24b".to_string()]);
        let response = namespace.drop_table(drop).await.unwrap();
        assert!(response.location.is_some());

        let mut exists = TableExistsRequest::new();
        exists.id = Some(vec!["a%24b".to_string()]);
        let error = namespace.table_exists(exists).await.unwrap_err();
        assert!(matches!(
            error,
            lance_core::Error::Namespace { ref source, .. }
                if matches!(
                    source.downcast_ref(),
                    Some(lance_namespace::error::NamespaceError::TableNotFound { .. })
                )
        ));
        assert!(error.to_string().contains("Table not found"));
    }

    #[derive(Debug)]
    enum ManifestAccess {
        Get,
        GetRefreshed,
        GetMut,
    }

    /// Readers and writers holding a manifest created by a released old writer
    /// must observe newer commits after cleanup removes the immediate successor.
    #[rstest]
    #[case::get(ManifestAccess::Get)]
    #[case::get_refreshed(ManifestAccess::GetRefreshed)]
    #[case::get_mut(ManifestAccess::GetMut)]
    #[tokio::test]
    async fn test_legacy_auto_cleanup_manifest_reload_skips_removed_versions(
        #[case] access: ManifestAccess,
    ) {
        let temp_dir = copy_test_data_to_tmp("v6.0.1/dir_manifest/namespace").unwrap();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_uri = format!("{}/{}", temp_path, MANIFEST_TABLE_NAME);
        // Directory listing would surface tables the manifest misses, so the
        // namespaces read only the manifest.
        let build_namespace = || {
            DirectoryNamespaceBuilder::new(temp_path)
                .manifest_enabled(true)
                .dir_listing_enabled(false)
                .build()
        };

        let manifest_ds = DatasetBuilder::from_uri(&manifest_uri)
            .load()
            .await
            .unwrap();
        assert!(has_auto_cleanup_config(manifest_ds.manifest()));
        assert_eq!(
            manifest_ds.manifest().config["lance.auto_cleanup.interval"],
            "20"
        );
        assert_eq!(
            manifest_ds.manifest().config["lance.auto_cleanup.older_than"],
            "14days"
        );
        let legacy_version = manifest_ds.version().version;
        let wrapper = DatasetConsistencyWrapper::new(manifest_ds);
        let reader = build_namespace().await.unwrap();
        let writer = build_namespace().await.unwrap();
        create_manifest_only_table(&writer, "t2").await;
        create_manifest_only_table(&writer, "t3").await;

        let latest = DatasetBuilder::from_uri(&manifest_uri)
            .load()
            .await
            .unwrap();
        let latest_version = latest.version().version;
        assert_eq!(latest_version, legacy_version + 2);
        assert!(!has_auto_cleanup_config(latest.manifest()));
        let policy = CleanupPolicyBuilder::default()
            .retain_n_versions(&latest, 1)
            .await
            .unwrap()
            .delete_unverified(true)
            .build();
        latest.cleanup_with_policy(policy).await.unwrap();
        let error = latest
            .checkout_version(legacy_version + 1)
            .await
            .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::DatasetNotFound { .. }),
            "unexpected missing-version error: {error:?}"
        );
        assert!(error.to_string().contains("not found"));

        let reloaded_version = match access {
            ManifestAccess::Get => wrapper.get().await.unwrap().version().version,
            ManifestAccess::GetRefreshed => {
                wrapper.get_refreshed().await.unwrap().version().version
            }
            ManifestAccess::GetMut => wrapper.get_mut().await.unwrap().version().version,
        };
        assert_eq!(reloaded_version, latest_version);
        assert!(!has_auto_cleanup_config(
            wrapper.get().await.unwrap().manifest()
        ));

        let mut list_request = ListTablesRequest::new();
        list_request.id = Some(vec![]);
        let mut tables = reader
            .list_tables(list_request.clone())
            .await
            .unwrap()
            .tables;
        tables.sort();
        assert_eq!(tables, vec!["t1", "t2", "t3"]);

        // Once refreshed to a policy-free version, the successor fast path must
        // still observe subsequent writes.
        create_manifest_only_table(&writer, "t4").await;
        assert_eq!(
            wrapper.get().await.unwrap().version().version,
            latest_version + 1
        );
        let mut tables = reader.list_tables(list_request).await.unwrap().tables;
        tables.sort();
        assert_eq!(tables, vec!["t1", "t2", "t3", "t4"]);
    }

    #[tokio::test]
    async fn test_rename_mutation_uses_latest_source_row() {
        let temp_dir = TempStdDir::default();
        let manifest_ns = create_manifest_namespace(temp_dir.to_str().unwrap(), false).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "source".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("initial.lance".to_string()),
                    metadata: Some(r#"{"version":"initial"}"#.to_string()),
                }],
                Some(vec!["initial_base".to_string()]),
            )
            .await
            .unwrap();
        let initial = manifest_ns
            .query_manifest_for_table("source")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(initial.location, "initial.lance");

        manifest_ns.delete_from_manifest("source").await.unwrap();
        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "source".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("latest.lance".to_string()),
                    metadata: Some(r#"{"version":"latest"}"#.to_string()),
                }],
                Some(vec!["latest_base".to_string()]),
            )
            .await
            .unwrap();

        manifest_ns
            .rename_in_manifest("source", "destination".to_string())
            .await
            .unwrap();

        let renamed = manifest_ns
            .query_manifest_for_table("destination")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(renamed.location, "latest.lance");
        assert_eq!(
            renamed.metadata,
            Some(HashMap::from([(
                "version".to_string(),
                "latest".to_string()
            )]))
        );
        assert_eq!(
            manifest_base_objects(&manifest_ns).await["destination"],
            Some(vec!["latest_base".to_string()])
        );
        assert!(
            manifest_ns
                .query_manifest_for_table("source")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_rename_mutation_rejects_source_replaced_by_namespace() {
        let temp_dir = TempStdDir::default();
        let manifest_ns = create_manifest_namespace(temp_dir.to_str().unwrap(), false).await;
        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "source".to_string(),
                    object_type: ObjectType::Namespace,
                    location: None,
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let error = manifest_ns
            .rename_in_manifest("source", "destination".to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("is no longer a table"));
        assert!(
            manifest_ns
                .query_manifest_for_table("destination")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_manifest_rewrite_preserves_utf8_metadata_and_base_objects() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, true).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "view".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("view.lance".to_string()),
                    metadata: Some(r#"{"kind":"view"}"#.to_string()),
                }],
                Some(vec!["base_a".to_string(), "base_b".to_string()]),
            )
            .await
            .unwrap();
        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "other".to_string(),
                    object_type: ObjectType::Namespace,
                    location: None,
                    metadata: Some(r#"{"kind":"namespace"}"#.to_string()),
                }],
                None,
            )
            .await
            .unwrap();

        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        let metadata_field = dataset_guard.schema().field("metadata").unwrap();
        assert_eq!(metadata_field.data_type(), DataType::Utf8);
        drop(dataset_guard);

        let base_objects = manifest_base_objects(&manifest_ns).await;
        assert_eq!(
            base_objects.get("view").cloned().unwrap(),
            Some(vec!["base_a".to_string(), "base_b".to_string()])
        );
        assert_eq!(base_objects.get("other").cloned().unwrap(), None);
    }

    #[tokio::test]
    async fn test_manifest_rewrite_replacement_indices_are_versioned() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, true).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                Some(vec!["base".to_string()]),
            )
            .await
            .unwrap();

        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        let dataset_version = dataset_guard.version().version;
        let indices = dataset_guard.load_indices().await.unwrap();
        let names = indices
            .iter()
            .map(|index| index.name.as_str())
            .collect::<HashSet<_>>();
        assert!(names.contains(OBJECT_ID_INDEX_NAME));
        assert!(names.contains(OBJECT_TYPE_INDEX_NAME));
        assert!(names.contains(BASE_OBJECTS_INDEX_NAME));
        for index in indices.iter() {
            assert_eq!(index.dataset_version, dataset_version);
            assert!(!index.fragment_bitmap.as_ref().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn test_manifest_rewrite_empty_manifest_keeps_replacement_indices_valid() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, true).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();
        manifest_ns.delete_from_manifest("table").await.unwrap();

        assert!(!manifest_ns.manifest_contains_object("table").await.unwrap());
        let (mut scanner, _) = manifest_ns.manifest_scanner().await.unwrap();
        scanner.project(&["object_id"]).unwrap();
        let rows = ManifestNamespace::execute_scanner(scanner)
            .await
            .unwrap()
            .into_iter()
            .map(|batch| batch.num_rows())
            .sum::<usize>();
        assert_eq!(rows, 0);

        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        let dataset_version = dataset_guard.version().version;
        let indices = dataset_guard.load_indices().await.unwrap();
        let names = indices
            .iter()
            .map(|index| index.name.as_str())
            .collect::<HashSet<_>>();
        assert!(names.contains(OBJECT_ID_INDEX_NAME));
        assert!(names.contains(OBJECT_TYPE_INDEX_NAME));
        assert!(names.contains(BASE_OBJECTS_INDEX_NAME));
        for index in indices.iter() {
            assert_eq!(index.dataset_version, dataset_version);
        }
    }

    #[tokio::test]
    async fn test_manifest_rewrite_fragment_bitmap_uses_overwrite_fragment_ids() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, false).await;
        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        let fragments = vec![Fragment::new(0), Fragment::new(0), Fragment::new(7)];

        let manifest = ManifestNamespace::manifest_from_overwrite_transaction(
            dataset_guard.manifest(),
            dataset_guard.manifest().schema.clone(),
            &fragments,
        );

        let fragment_ids = manifest
            .fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>();
        assert_eq!(fragment_ids, vec![0, 1, 7]);
        assert_eq!(
            ManifestNamespace::manifest_fragment_bitmap(&manifest)
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            vec![0, 1, 7]
        );
    }

    #[tokio::test]
    async fn test_manifest_writes_reject_unknown_writer_flag_before_staging() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, false).await;
        let data_paths_before = manifest_data_paths(&manifest_ns).await;
        let original_version = {
            let mut dataset = manifest_ns.manifest_dataset.get_mut().await.unwrap();
            let mut manifest = dataset.manifest().clone();
            manifest.writer_feature_flags |= FLAG_UNKNOWN << 1;
            let version = manifest.version;
            dataset.manifest = Arc::new(manifest);
            version
        };

        let entries_before = dir_entry_names(temp_path);
        let mut declare_request = DeclareTableRequest::new();
        declare_request.id = Some(vec!["declared_table".to_string()]);
        let error = manifest_ns
            .declare_table(declare_request)
            .await
            .unwrap_err();
        assert!(
            error.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {error}"
        );
        assert_eq!(dir_entry_names(temp_path), entries_before);

        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["new_table".to_string()]);
        let error = manifest_ns
            .create_table(create_request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap_err();
        assert!(
            error.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {error}"
        );
        assert_eq!(dir_entry_names(temp_path), entries_before);

        let error = manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap_err();

        assert!(
            error.to_string().to_lowercase().contains("upgrade"),
            "expected an upgrade error, got: {error}"
        );
        assert_eq!(
            manifest_ns
                .manifest_dataset
                .get()
                .await
                .unwrap()
                .version()
                .version,
            original_version
        );
        assert_eq!(manifest_data_paths(&manifest_ns).await, data_paths_before);
    }

    /// A reader that arrives after a waiting `get_mut()` must be served after
    /// it. tokio's `RwLock` guarantees that only once the writer is queued on
    /// the write lock: if `get_mut()` first queued as a reader to reload, the
    /// later reader would be admitted alongside it, and a reader that holds
    /// its permit until the writer is done would then block the write lock
    /// forever.
    #[tokio::test]
    async fn test_get_mut_is_served_before_later_readers() {
        let temp_dir = TempStdDir::default();
        let manifest_ns = create_manifest_namespace(temp_dir.to_str().unwrap(), false).await;
        let wrapper = manifest_ns.manifest_dataset.clone();

        // Hold the lock exclusively so both tasks below park on their first
        // lock request, in spawn order. The current-thread test runtime polls
        // each spawned task before this task resumes from `yield_now`.
        let blocker = wrapper.0.write().await;
        let writer = {
            let wrapper = wrapper.clone();
            tokio::spawn(async move {
                wrapper.get_mut().await.unwrap();
            })
        };
        tokio::task::yield_now().await;

        // The late reader takes a single read permit and keeps it until told
        // to let go. A raw lock rather than `get()` so that it never releases
        // and re-acquires the permit around a reload probe, which would leave
        // a window for the writer's request to slip in ahead of it.
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let late_reader = {
            let wrapper = wrapper.clone();
            tokio::spawn(async move {
                let guard = wrapper.0.read().await;
                release_rx.await.unwrap();
                drop(guard);
            })
        };
        tokio::task::yield_now().await;

        drop(blocker);
        timeout(Duration::from_secs(10), writer)
            .await
            .expect("get_mut() waited on a reader that arrived after it")
            .unwrap();
        release_tx.send(()).unwrap();
        timeout(Duration::from_secs(10), late_reader)
            .await
            .expect("the late reader did not finish after the writer released the lock")
            .unwrap();
    }

    #[tokio::test]
    async fn test_manifest_noop_delete_uses_latest_snapshot() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let stale_ns = create_manifest_namespace(temp_path, false).await;
        let writer_ns = create_manifest_namespace(temp_path, false).await;

        writer_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "late_table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("late_table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        stale_ns.delete_from_manifest("late_table").await.unwrap();

        let check_ns = create_manifest_namespace(temp_path, false).await;
        assert!(
            !check_ns
                .manifest_contains_object("late_table")
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_manifest_noop_delete_cleans_uncommitted_data_file() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, false).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let before = manifest_data_paths(&manifest_ns).await;
        assert!(!before.is_empty());

        manifest_ns
            .delete_from_manifest("missing_table")
            .await
            .unwrap();

        let after = manifest_data_paths(&manifest_ns).await;
        assert_eq!(after, before);
    }

    #[tokio::test]
    async fn test_manifest_final_commit_failure_cleans_uncommitted_rewrite_files() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace_with_retries(temp_path, true, Some(0)).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let before_data_paths = manifest_data_paths(&manifest_ns).await;
        let before_index_paths = manifest_index_paths(&manifest_ns).await;

        let result = manifest_ns
            .rewrite_manifest("Failed to test manifest cleanup", || {
                CommitConflictAfterRewriteMutation {
                    root: temp_path.to_string(),
                    conflict_object_id: "conflicting_table".to_string(),
                }
            })
            .await;
        assert!(result.is_err());

        let after_data_paths = manifest_data_paths(&manifest_ns).await;
        assert!(before_data_paths.is_subset(&after_data_paths));
        assert_eq!(after_data_paths.len(), before_data_paths.len() + 1);
        assert_eq!(manifest_index_paths(&manifest_ns).await, before_index_paths);
        assert!(
            manifest_ns
                .manifest_contains_object("conflicting_table")
                .await
                .unwrap()
        );
        assert!(
            !manifest_ns
                .manifest_contains_object("attempted_table")
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_manifest_commit_visible_on_memory_store() {
        // Regression: the commit must use the same object store the manifest dataset reads
        // from. On `memory://` the namespace store and the dataset store can be different
        // in-memory instances, so a commit written to the wrong one is invisible to reads
        // (manifests as stale version -> endless conflict / "not found").
        let manifest_ns = create_manifest_namespace("memory://test_commit_visible", false).await;
        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();
        assert!(manifest_ns.manifest_contains_object("table").await.unwrap());
        // A second sequential commit must not falsely conflict.
        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table2".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table2.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();
        assert!(
            manifest_ns
                .manifest_contains_object("table2")
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn test_manifest_commit_uses_inline_transaction() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, false).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        let manifest = dataset_guard.manifest();
        // The overwrite transaction is embedded inline in the manifest, never written as a
        // separate _transactions/*.txn file.
        assert!(manifest.transaction_section.is_some());
        assert!(manifest.transaction_file.is_none());
    }

    /// The `__manifest` overwrite always inlines its transaction, so only the
    /// inline case exists on this path.
    #[tokio::test]
    async fn test_manifest_commit_passes_transaction_id_to_commit_handler() {
        /// Records `(transaction_uuid, read_version, inline)` for every attempt
        /// that reaches it through `commit_with_transaction_id`.
        #[derive(Debug, Default)]
        struct RecordingCommitHandler {
            attempts: std::sync::Mutex<Vec<(String, u64, bool)>>,
        }

        #[lance_derive::async_trait]
        impl CommitHandler for RecordingCommitHandler {
            async fn commit(
                &self,
                manifest: &mut Manifest,
                indices: Option<Vec<IndexMetadata>>,
                base_path: &Path,
                storage: &Storage,
                manifest_writer: ManifestWriter,
                naming_scheme: ManifestNamingScheme,
                transaction: Option<ManifestTransaction>,
            ) -> std::result::Result<ManifestLocation, CommitError> {
                RenameCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await
            }

            async fn commit_with_transaction_id(
                &self,
                manifest: &mut Manifest,
                indices: Option<Vec<IndexMetadata>>,
                base_path: &Path,
                storage: &Storage,
                manifest_writer: ManifestWriter,
                naming_scheme: ManifestNamingScheme,
                transaction: Option<ManifestTransaction>,
                transaction_uuid: &str,
                read_version: u64,
            ) -> std::result::Result<ManifestLocation, CommitError> {
                self.attempts.lock().unwrap().push((
                    transaction_uuid.to_string(),
                    read_version,
                    transaction.is_some(),
                ));
                RenameCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await
            }
        }

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let mut manifest_ns = create_manifest_namespace(temp_path, false).await;
        let recorder = Arc::new(RecordingCommitHandler::default());
        let manifest_dataset =
            DatasetBuilder::from_uri(format!("{temp_path}/{MANIFEST_TABLE_NAME}"))
                .with_commit_handler(recorder.clone())
                .load()
                .await
                .unwrap();
        manifest_ns.manifest_dataset = DatasetConsistencyWrapper::new(manifest_dataset);

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let dataset_guard = manifest_ns.manifest_dataset.get().await.unwrap();
        assert!(dataset_guard.manifest().transaction_section.is_some());
        let persisted = dataset_guard.read_transaction().await.unwrap().unwrap();
        assert_eq!(
            *recorder.attempts.lock().unwrap(),
            vec![(persisted.uuid, persisted.read_version, true)]
        );
    }

    #[tokio::test]
    async fn test_manifest_commit_outcome_attributes_transaction() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace(temp_path, false).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();

        let dataset = Arc::new(manifest_ns.manifest_dataset.get().await.unwrap().clone());
        let version = dataset.manifest().version;
        let transaction = dataset.read_transaction().await.unwrap().unwrap();

        for (version, transaction_uuid, expected) in [
            (
                version,
                transaction.uuid.as_str(),
                ManifestCommitOutcome::Landed,
            ),
            (
                version,
                "another-transaction",
                ManifestCommitOutcome::NotLanded,
            ),
            // The PUT for a missing version may still be in flight.
            (
                version + 100,
                transaction.uuid.as_str(),
                ManifestCommitOutcome::Unknown,
            ),
        ] {
            assert_eq!(
                manifest_ns
                    .manifest_commit_outcome(&dataset, version, transaction_uuid)
                    .await,
                expected
            );
        }
    }

    /// What storage does with the next manifest commit before its reply is lost.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum LostReply {
        /// The commit landed and can be read back.
        Landed,
        /// The commit landed but reading it back fails too.
        LandedUnreadable,
        /// The PUT is still running when the client gives up on it.
        InFlight,
    }

    type InFlightCommit = (
        oneshot::Sender<()>,
        tokio::task::JoinHandle<std::result::Result<ManifestLocation, CommitError>>,
    );

    #[derive(Debug, Default)]
    struct LostReplyCommitHandler {
        next_commit: std::sync::Mutex<Option<LostReply>>,
        is_readback_down: AtomicBool,
        in_flight: std::sync::Mutex<Option<InFlightCommit>>,
    }

    impl LostReplyCommitHandler {
        /// Let storage recover: reads work again and an in-flight PUT completes.
        async fn recover(&self) {
            self.is_readback_down.store(false, Ordering::SeqCst);
            let in_flight = self.in_flight.lock().unwrap().take();
            if let Some((release, commit)) = in_flight {
                release.send(()).unwrap();
                commit.await.unwrap().unwrap();
            }
        }
    }

    #[lance_derive::async_trait]
    impl CommitHandler for LostReplyCommitHandler {
        async fn resolve_version_location(
            &self,
            base_path: &Path,
            version: u64,
            storage: &Storage,
        ) -> lance_core::Result<ManifestLocation> {
            if self.is_readback_down.load(Ordering::SeqCst) {
                return Err(lance_core::Error::io("simulated readback failure"));
            }
            RenameCommitHandler
                .resolve_version_location(base_path, version, storage)
                .await
        }

        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &Path,
            storage: &Storage,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<ManifestTransaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            let lost_reply = self.next_commit.lock().unwrap().take();
            let Some(lost_reply) = lost_reply else {
                return RenameCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await;
            };

            let mut manifest = manifest.clone();
            let base_path = base_path.clone();
            let storage = storage.clone();
            let (release, released) = oneshot::channel();
            let commit = tokio::spawn(async move {
                released.await.unwrap();
                RenameCommitHandler
                    .commit(
                        &mut manifest,
                        indices,
                        &base_path,
                        &storage,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await
            });
            if lost_reply == LostReply::InFlight {
                *self.in_flight.lock().unwrap() = Some((release, commit));
            } else {
                release.send(()).unwrap();
                commit.await.unwrap()?;
            }
            self.is_readback_down
                .store(lost_reply == LostReply::LandedUnreadable, Ordering::SeqCst);
            Err(CommitError::OtherError(lance_core::Error::io(
                "simulated lost commit reply",
            )))
        }
    }

    async fn create_lost_reply_namespace(
        root: &str,
    ) -> (ManifestNamespace, Arc<LostReplyCommitHandler>) {
        let mut manifest_ns = create_manifest_namespace(root, true).await;
        let handler = Arc::new(LostReplyCommitHandler::default());
        let manifest_dataset = DatasetBuilder::from_uri(format!("{root}/{MANIFEST_TABLE_NAME}"))
            .with_commit_handler(handler.clone())
            .load()
            .await
            .unwrap();
        manifest_ns.manifest_dataset = DatasetConsistencyWrapper::new(manifest_dataset);
        (manifest_ns, handler)
    }

    async fn assert_latest_manifest_files_exist(manifest_ns: &ManifestNamespace) {
        let dataset = manifest_ns.manifest_dataset.get().await.unwrap().clone();
        let data_paths = manifest_data_paths(manifest_ns).await;
        for file in dataset
            .manifest()
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
        {
            assert!(
                data_paths
                    .iter()
                    .any(|path| path.ends_with(file.path.as_str())),
                "version {} references deleted data file {}",
                dataset.version().version,
                file.path
            );
        }
        let index_paths = manifest_index_paths(manifest_ns).await;
        for index in dataset.load_indices().await.unwrap().iter() {
            let index_uuid = index.uuid.to_string();
            assert!(
                index_paths.iter().any(|path| path.contains(&index_uuid)),
                "version {} references deleted index {} ({index_uuid})",
                dataset.version().version,
                index.name
            );
        }
    }

    #[rstest]
    #[case::readback_fails(LostReply::LandedUnreadable)]
    #[case::put_still_in_flight(LostReply::InFlight)]
    #[tokio::test]
    async fn test_manifest_commit_with_unknown_outcome_keeps_staged_files(
        #[case] lost_reply: LostReply,
    ) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let (manifest_ns, handler) = create_lost_reply_namespace(temp_path).await;

        *handler.next_commit.lock().unwrap() = Some(lost_reply);
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(vec!["child".to_string()]);
        let result = manifest_ns.create_namespace(request).await;
        handler.recover().await;

        // The commit is now visible, so a new reader must find every file it references.
        let reopened = create_manifest_namespace(temp_path, true).await;
        assert_latest_manifest_files_exist(&reopened).await;
        assert!(reopened.manifest_contains_object("child").await.unwrap());

        let error = result.unwrap_err();
        assert!(error.is_commit_status_unknown(), "{error:?}");
        assert!(
            error.to_string().contains("simulated lost commit reply"),
            "{error}"
        );
    }

    /// Dropping the last entry stages no data file, so the landed commit can only be
    /// recognized by its transaction.
    #[tokio::test]
    async fn test_manifest_lost_reply_when_dropping_last_entry_succeeds() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let (manifest_ns, handler) = create_lost_reply_namespace(temp_path).await;
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(vec!["child".to_string()]);
        manifest_ns.create_namespace(request).await.unwrap();

        *handler.next_commit.lock().unwrap() = Some(LostReply::Landed);
        let mut request = DropNamespaceRequest::new();
        request.id = Some(vec!["child".to_string()]);
        let result = manifest_ns.drop_namespace(request).await;

        let reopened = create_manifest_namespace(temp_path, true).await;
        assert_latest_manifest_files_exist(&reopened).await;
        assert!(!reopened.manifest_contains_object("child").await.unwrap());
        result.unwrap();
    }

    #[tokio::test]
    async fn test_manifest_delete_conflict_with_concurrent_delete_succeeds() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let manifest_ns = create_manifest_namespace_with_retries(temp_path, false, Some(0)).await;

        manifest_ns
            .insert_into_manifest_with_metadata(
                vec![ManifestEntry {
                    object_id: "table".to_string(),
                    object_type: ObjectType::Table,
                    location: Some("table.lance".to_string()),
                    metadata: None,
                }],
                None,
            )
            .await
            .unwrap();
        assert!(manifest_ns.manifest_contains_object("table").await.unwrap());

        // A concurrent writer deletes "table" and commits first, so our own delete commit
        // conflicts while "table" is already gone. Native resolution treats the goal as
        // achieved and succeeds instead of erroring or retrying forever.
        let result = manifest_ns
            .rewrite_manifest("Failed to delete from manifest", || {
                ConcurrentDeleteBeforeCommitMutation {
                    inner: DeleteObjectMutation {
                        object_id: "table".to_string(),
                        location: None,
                        drop_guard: None,
                        overlap: None,
                        deleted: false,
                    },
                    root: temp_path.to_string(),
                    target: "table".to_string(),
                }
            })
            .await;

        assert!(result.is_ok(), "delete should succeed: {result:?}");
        assert!(!manifest_ns.manifest_contains_object("table").await.unwrap());
    }

    /// What another client does to table `people` during a drop or overwrite.
    #[derive(Debug, Clone, Copy)]
    enum ConcurrentChange {
        Drop,
        Rename,
        Deregister,
        Replace,
        RegisterAlias,
    }

    impl ConcurrentChange {
        async fn apply(self, namespace: &DirectoryNamespace) {
            let id = Some(vec!["people".to_string()]);
            match self {
                Self::Drop => {
                    let mut request = DropTableRequest::new();
                    request.id = id;
                    namespace.drop_table(request).await.unwrap();
                }
                Self::Rename => {
                    let mut request = RenameTableRequest::new("renamed".to_string());
                    request.id = id;
                    namespace.rename_table(request).await.unwrap();
                }
                Self::Deregister => {
                    let mut request = DeregisterTableRequest::new();
                    request.id = id;
                    namespace.deregister_table(request).await.unwrap();
                }
                Self::RegisterAlias => {
                    let mut request = DescribeTableRequest::new();
                    request.id = id;
                    let response = namespace.describe_table(request).await.unwrap();
                    let location = response.location.unwrap();
                    let directory = location.rsplit('/').next().unwrap();
                    let mut request = RegisterTableRequest::new(directory.to_string());
                    request.id = Some(vec!["alias".to_string()]);
                    LanceNamespace::register_table(namespace, request)
                        .await
                        .unwrap();
                }
                Self::Replace => {
                    let mut request = DropTableRequest::new();
                    request.id = id.clone();
                    namespace.drop_table(request).await.unwrap();
                    let mut request = CreateTableRequest::new();
                    request.id = id;
                    namespace
                        .create_table(request, Bytes::from(create_test_ipc_data()))
                        .await
                        .unwrap();
                }
            }
        }
    }

    /// Lets another client commit a change right before the next manifest commit.
    #[derive(Debug)]
    struct ConcurrentChangeCommitHandler {
        root: String,
        change: std::sync::Mutex<Option<ConcurrentChange>>,
    }

    #[lance_derive::async_trait]
    impl CommitHandler for ConcurrentChangeCommitHandler {
        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &Path,
            storage: &Storage,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<ManifestTransaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            let change = self.change.lock().unwrap().take();
            if let Some(change) = change {
                let root = self.root.clone();
                std::thread::spawn(move || {
                    let runtime = tokio::runtime::Runtime::new().unwrap();
                    runtime.block_on(async move {
                        let other_client = create_manifest_only_namespace(&root).await;
                        change.apply(&other_client).await;
                    });
                })
                .join()
                .unwrap();
            }
            RenameCommitHandler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    async fn create_manifest_only_namespace(root: &str) -> DirectoryNamespace {
        DirectoryNamespaceBuilder::new(root)
            .manifest_enabled(true)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap()
    }

    /// Creates table `people` with 3 rows. Returns its location and a client whose next
    /// manifest commit runs after another client has applied `change`.
    async fn create_table_changed_before_commit(
        root: &str,
        change: ConcurrentChange,
    ) -> (String, DirectoryNamespace) {
        let namespace = create_manifest_only_namespace(root).await;
        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["people".to_string()]);
        let response = namespace
            .create_table(request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();

        let mut manifest_ns = create_manifest_namespace(root, true).await;
        let manifest_dataset = DatasetBuilder::from_uri(format!("{root}/{MANIFEST_TABLE_NAME}"))
            .with_commit_handler(Arc::new(ConcurrentChangeCommitHandler {
                root: root.to_string(),
                change: std::sync::Mutex::new(Some(change)),
            }))
            .load()
            .await
            .unwrap();
        manifest_ns.manifest_dataset = DatasetConsistencyWrapper::new(manifest_dataset);
        let client = create_manifest_only_namespace(root).await;
        assert!(client.write_manifest_ns.set(Arc::new(manifest_ns)).is_ok());
        (response.location.unwrap(), client)
    }

    /// The location of a root table, or `None` if a new client cannot find it.
    async fn root_table_location(root: &str, name: &str) -> Option<String> {
        let mut request = DescribeTableRequest::new();
        request.id = Some(vec![name.to_string()]);
        let namespace = create_manifest_only_namespace(root).await;
        let response = namespace.describe_table(request).await.ok()?;
        response.location
    }

    async fn assert_three_rows(location: &str) {
        let dataset = Dataset::open(location).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
    }

    fn assert_table_changed<T>(result: lance_core::Result<T>) {
        let error = result.err().unwrap().to_string();
        assert!(error.contains("was concurrently removed"), "{error}");
    }

    /// A drop that loses to a rename, deregister or replacement of the table must keep
    /// the data and the entry that the other change left behind.
    #[rstest]
    #[case::renamed(ConcurrentChange::Rename, Some("renamed"))]
    #[case::deregistered(ConcurrentChange::Deregister, None)]
    #[case::replaced(ConcurrentChange::Replace, Some("people"))]
    #[tokio::test]
    async fn test_drop_table_changed_concurrently(
        #[case] change: ConcurrentChange,
        #[case] surviving_name: Option<&str>,
    ) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let (created_location, client) = create_table_changed_before_commit(root, change).await;

        let mut request = DropTableRequest::new();
        request.id = Some(vec!["people".to_string()]);
        let result = client.drop_table(request).await;

        let location = match surviving_name {
            Some(name) => root_table_location(root, name).await.unwrap(),
            None => created_location,
        };
        assert_three_rows(&location).await;
        assert_table_changed(result);
    }

    /// A drop refuses to delete files that another table uses. A table registered at the
    /// location while the drop runs needs the same protection.
    #[tokio::test]
    async fn test_drop_table_with_concurrently_registered_alias() {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let (created_location, client) =
            create_table_changed_before_commit(root, ConcurrentChange::RegisterAlias).await;

        let mut request = DropTableRequest::new();
        request.id = Some(vec!["people".to_string()]);
        let result = client.drop_table(request).await;

        assert_three_rows(&created_location).await;
        for name in ["people", "alias"] {
            assert_eq!(
                root_table_location(root, name).await.as_ref(),
                Some(&created_location)
            );
        }
        let error = result.unwrap_err().to_string();
        assert!(error.contains("overlaps table 'alias'"), "{error}");
    }

    /// An overwrite that loses to a rename or drop must not register the old name again:
    /// it would share the renamed table's directory, or name a deleted one.
    #[rstest]
    #[case::renamed(ConcurrentChange::Rename)]
    #[case::dropped(ConcurrentChange::Drop)]
    #[tokio::test]
    async fn test_overwrite_table_changed_concurrently(#[case] change: ConcurrentChange) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let (created_location, client) = create_table_changed_before_commit(root, change).await;

        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["people".to_string()]);
        request.mode = Some("overwrite".to_string());
        let result = client
            .create_table(request, Bytes::from(create_test_ipc_data()))
            .await;

        assert_eq!(root_table_location(root, "people").await, None);
        if matches!(change, ConcurrentChange::Rename) {
            let location = root_table_location(root, "renamed").await.unwrap();
            assert_eq!(location, created_location);
            assert_three_rows(&location).await;
        }
        assert_table_changed(result);
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_namespace_basic_create_and_list(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        // Create a DirectoryNamespace with manifest enabled (default)
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Verify we can list tables (should be empty)
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0);

        // Create a test table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);

        let _response = dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // List tables again - should see our new table
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);
        assert_eq!(response.tables[0], "test_table");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_namespace_table_exists(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Check non-existent table
        let mut request = TableExistsRequest::new();
        request.id = Some(vec!["nonexistent".to_string()]);
        let result = dir_namespace.table_exists(request).await;
        assert!(result.is_err());

        // Create table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Check existing table
        let mut request = TableExistsRequest::new();
        request.id = Some(vec!["test_table".to_string()]);
        let result = dir_namespace.table_exists(request).await;
        assert!(result.is_ok());

        // A namespace's id is not a table. A root id would be answered from
        // the directory listing, so check a child id.
        let mut create_ns_req = CreateNamespaceRequest::new();
        create_ns_req.id = Some(vec!["ns".to_string()]);
        dir_namespace.create_namespace(create_ns_req).await.unwrap();
        let mut create_ns_req = CreateNamespaceRequest::new();
        create_ns_req.id = Some(vec!["ns".to_string(), "child".to_string()]);
        dir_namespace.create_namespace(create_ns_req).await.unwrap();
        let mut request = TableExistsRequest::new();
        request.id = Some(vec!["ns".to_string(), "child".to_string()]);
        let err = dir_namespace.table_exists(request).await.unwrap_err();
        assert!(err.to_string().contains("Table not found"), "{err}");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_namespace_describe_table(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Describe non-existent table
        let mut request = DescribeTableRequest::new();
        request.id = Some(vec!["nonexistent".to_string()]);
        let result = dir_namespace.describe_table(request).await;
        assert!(result.is_err());

        // Create table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Describe existing table
        let mut request = DescribeTableRequest::new();
        request.id = Some(vec!["test_table".to_string()]);
        let response = dir_namespace.describe_table(request).await.unwrap();
        assert!(response.location.is_some());
        assert!(response.location.unwrap().contains("test_table"));
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_namespace_drop_table(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Verify table exists
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);

        // Drop table
        let mut drop_request = DropTableRequest::new();
        drop_request.id = Some(vec!["test_table".to_string()]);
        let _response = dir_namespace.drop_table(drop_request).await.unwrap();

        // Verify table is gone
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0);
    }

    #[tokio::test]
    async fn test_list_tables_pagination_limit_zero() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .unwrap();

        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["alpha".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        let response = dir_namespace
            .list_tables(ListTablesRequest {
                id: Some(vec![]),
                limit: Some(0),
                ..Default::default()
            })
            .await
            .unwrap();

        assert!(response.tables.is_empty());
        assert!(response.page_token.is_none());
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_namespace_multiple_tables(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create multiple tables
        let buffer = create_test_ipc_data();
        for i in 1..=3 {
            let mut create_request = CreateTableRequest::new();
            create_request.id = Some(vec![format!("table{}", i)]);
            dir_namespace
                .create_table(create_request, Bytes::from(buffer.clone()))
                .await
                .unwrap();
        }

        // List all tables
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 3);
        assert!(response.tables.contains(&"table1".to_string()));
        assert!(response.tables.contains(&"table2".to_string()));
        assert!(response.tables.contains(&"table3".to_string()));
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_directory_only_mode(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        // Create a DirectoryNamespace with manifest disabled
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .manifest_enabled(false)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Verify we can list tables (should be empty)
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0);

        // Create a test table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);

        // Create table - this should use directory-only mode
        let _response = dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // List tables - should see our new table
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);
        assert_eq!(response.tables[0], "test_table");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_dual_mode_merge(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        // Create a DirectoryNamespace with both manifest and directory enabled
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .manifest_enabled(true)
            .dir_listing_enabled(true)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create tables through manifest
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["table1".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // List tables - should see table from both manifest and directory
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);
        assert_eq!(response.tables[0], "table1");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_manifest_only_mode(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        // Create a DirectoryNamespace with only manifest enabled
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .manifest_enabled(true)
            .dir_listing_enabled(false)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // List tables - should only use manifest
        let mut request = ListTablesRequest::new();
        request.id = Some(vec![]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 1);
        assert_eq!(response.tables[0], "test_table");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_nonexistent_table(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Try to drop non-existent table
        let mut drop_request = DropTableRequest::new();
        drop_request.id = Some(vec!["nonexistent".to_string()]);
        let result = dir_namespace.drop_table(drop_request).await;
        assert!(result.is_err());
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_duplicate_table_fails(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer.clone()))
            .await
            .unwrap();

        // Try to create table with same name - should fail
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        let result = dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await;
        assert!(result.is_err());
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_child_namespace(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, ListNamespacesRequest, NamespaceExistsRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a child namespace
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        let result = dir_namespace.create_namespace(create_req).await;
        assert!(
            result.is_ok(),
            "Failed to create child namespace: {:?}",
            result.err()
        );

        // Verify namespace exists
        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["ns1".to_string()]),
            ..Default::default()
        };
        let result = dir_namespace.namespace_exists(exists_req).await;
        assert!(result.is_ok(), "Namespace should exist");

        // List child namespaces of root
        let list_req = ListNamespacesRequest {
            id: Some(vec![]),
            page_token: None,
            limit: None,
            ..Default::default()
        };
        let result = dir_namespace.list_namespaces(list_req).await;
        assert!(result.is_ok());
        let namespaces = result.unwrap();
        assert_eq!(namespaces.namespaces.len(), 1);
        assert_eq!(namespaces.namespaces[0], "ns1");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_nested_namespace(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, ListNamespacesRequest, NamespaceExistsRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create parent namespace
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Create nested child namespace
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string(), "child".to_string()]);
        let result = dir_namespace.create_namespace(create_req).await;
        assert!(
            result.is_ok(),
            "Failed to create nested namespace: {:?}",
            result.err()
        );

        // Verify nested namespace exists
        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["parent".to_string(), "child".to_string()]),
            ..Default::default()
        };
        let result = dir_namespace.namespace_exists(exists_req).await;
        assert!(result.is_ok(), "Nested namespace should exist");

        // List child namespaces of parent
        let list_req = ListNamespacesRequest {
            id: Some(vec!["parent".to_string()]),
            page_token: None,
            limit: None,
            ..Default::default()
        };
        let result = dir_namespace.list_namespaces(list_req).await;
        assert!(result.is_ok());
        let namespaces = result.unwrap();
        assert_eq!(namespaces.namespaces.len(), 1);
        assert_eq!(namespaces.namespaces[0], "child");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_namespace_without_parent_fails(#[case] inline_optimization: bool) {
        use lance_namespace::models::CreateNamespaceRequest;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Try to create nested namespace without parent
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["nonexistent_parent".to_string(), "child".to_string()]);
        let result = dir_namespace.create_namespace(create_req).await;
        assert!(result.is_err(), "Should fail when parent doesn't exist");

        // A table is not a parent namespace.
        let mut create_table_req = CreateTableRequest::new();
        create_table_req.id = Some(vec!["t".to_string()]);
        dir_namespace
            .create_table(create_table_req, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["t".to_string(), "child".to_string()]);
        let err = dir_namespace
            .create_namespace(create_req)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Namespace not found"), "{err}");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_child_namespace(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, DropNamespaceRequest, NamespaceExistsRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a child namespace
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Drop the namespace
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(vec!["ns1".to_string()]);
        let result = dir_namespace.drop_namespace(drop_req).await;
        assert!(
            result.is_ok(),
            "Failed to drop namespace: {:?}",
            result.err()
        );

        // Verify namespace no longer exists
        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["ns1".to_string()]),
            ..Default::default()
        };
        let result = dir_namespace.namespace_exists(exists_req).await;
        assert!(result.is_err(), "Namespace should not exist after drop");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_namespace_with_children_fails(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, DropNamespaceRequest, NamespaceExistsRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create parent and child namespaces
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string(), "child".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Try to drop parent namespace - should fail because it has children
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(vec!["parent".to_string()]);
        let result = dir_namespace.drop_namespace(drop_req).await;
        assert!(result.is_err(), "Should fail when namespace has children");

        // A table's id is not a namespace. Dropping it as one must leave the
        // table in place.
        let table_id = vec!["parent".to_string(), "t".to_string()];
        let mut create_table_req = CreateTableRequest::new();
        create_table_req.id = Some(table_id.clone());
        dir_namespace
            .create_table(create_table_req, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(table_id.clone());
        let err = dir_namespace.drop_namespace(drop_req).await.unwrap_err();
        assert!(err.to_string().contains("Namespace not found"), "{err}");
        let exists_req = NamespaceExistsRequest {
            id: Some(table_id.clone()),
            ..Default::default()
        };
        let err = dir_namespace
            .namespace_exists(exists_req)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Namespace not found"), "{err}");
        let mut request = TableExistsRequest::new();
        request.id = Some(table_id);
        dir_namespace.table_exists(request).await.unwrap();
    }

    /// Something another client does to namespace `team` or its contents.
    #[derive(Debug, Clone, Copy)]
    enum TeamChange {
        DropNamespace,
        CreateTable,
        DeclareTable,
        RegisterTable,
        RenameTableInto,
        CreateChildNamespace,
    }

    impl TeamChange {
        async fn apply(self, namespace: &DirectoryNamespace) -> lance_core::Result<()> {
            let child = Some(vec!["team".to_string(), "child".to_string()]);
            match self {
                Self::DropNamespace => {
                    let mut request = DropNamespaceRequest::new();
                    request.id = Some(vec!["team".to_string()]);
                    namespace.drop_namespace(request).await?;
                }
                Self::CreateTable => {
                    let mut request = CreateTableRequest::new();
                    request.id = child;
                    namespace
                        .create_table(request, Bytes::from(create_test_ipc_data()))
                        .await?;
                }
                Self::DeclareTable => {
                    let mut request = DeclareTableRequest::new();
                    request.id = child;
                    namespace.declare_table(request).await?;
                }
                Self::RegisterTable => {
                    let mut request = RegisterTableRequest::new("external.lance".to_string());
                    request.id = child;
                    LanceNamespace::register_table(namespace, request).await?;
                }
                Self::RenameTableInto => {
                    let mut request = RenameTableRequest::new("child".to_string());
                    request.id = Some(vec!["people".to_string()]);
                    request.new_namespace_id = Some(vec!["team".to_string()]);
                    namespace.rename_table(request).await?;
                }
                Self::CreateChildNamespace => {
                    let mut request = CreateNamespaceRequest::new();
                    request.id = child;
                    namespace.create_namespace(request).await?;
                }
            }
            Ok(())
        }
    }

    /// Lets another client commit `change` right before the next manifest commit.
    #[derive(Debug)]
    struct TeamChangeCommitHandler {
        root: String,
        change: std::sync::Mutex<Option<TeamChange>>,
    }

    #[lance_derive::async_trait]
    impl CommitHandler for TeamChangeCommitHandler {
        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &Path,
            storage: &Storage,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<ManifestTransaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            let change = self.change.lock().unwrap().take();
            if let Some(change) = change {
                let root = self.root.clone();
                std::thread::spawn(move || {
                    let runtime = tokio::runtime::Runtime::new().unwrap();
                    runtime.block_on(async move {
                        let other_client = open_manifest_only_namespace(&root).await;
                        change.apply(&other_client).await.unwrap();
                    });
                })
                .join()
                .unwrap();
            }
            RenameCommitHandler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    async fn open_manifest_only_namespace(root: &str) -> DirectoryNamespace {
        DirectoryNamespaceBuilder::new(root)
            .manifest_enabled(true)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap()
    }

    /// Creates root table `people` and the empty namespace `team`. Returns a client whose
    /// next manifest commit runs after another client has applied `change`.
    async fn create_team_changed_before_commit(
        root: &str,
        change: TeamChange,
    ) -> DirectoryNamespace {
        let namespace = open_manifest_only_namespace(root).await;
        let mut request = CreateTableRequest::new();
        request.id = Some(vec!["people".to_string()]);
        namespace
            .create_table(request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();
        let mut request = CreateNamespaceRequest::new();
        request.id = Some(vec!["team".to_string()]);
        namespace.create_namespace(request).await.unwrap();

        let mut manifest_ns = create_manifest_namespace(root, true).await;
        let manifest_dataset = DatasetBuilder::from_uri(format!("{root}/{MANIFEST_TABLE_NAME}"))
            .with_commit_handler(Arc::new(TeamChangeCommitHandler {
                root: root.to_string(),
                change: std::sync::Mutex::new(Some(change)),
            }))
            .load()
            .await
            .unwrap();
        manifest_ns.manifest_dataset = DatasetConsistencyWrapper::new(manifest_dataset);
        let client = open_manifest_only_namespace(root).await;
        assert!(client.write_manifest_ns.set(Arc::new(manifest_ns)).is_ok());
        client
    }

    /// The object ids a new client finds in the catalog.
    async fn catalog_object_ids(root: &str) -> Vec<&'static str> {
        let manifest_ns = create_manifest_namespace(root, true).await;
        let mut found = Vec::new();
        for object_id in ["people", "team", "team$child"] {
            if manifest_ns
                .manifest_contains_object(object_id)
                .await
                .unwrap()
            {
                found.push(object_id);
            }
        }
        found
    }

    #[rstest]
    #[case::create_table(TeamChange::CreateTable)]
    #[case::declare_table(TeamChange::DeclareTable)]
    #[case::register_table(TeamChange::RegisterTable)]
    #[case::rename_table(TeamChange::RenameTableInto)]
    #[case::create_namespace(TeamChange::CreateChildNamespace)]
    #[tokio::test]
    async fn test_add_child_to_concurrently_dropped_namespace(#[case] add_child: TeamChange) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let client = create_team_changed_before_commit(root, TeamChange::DropNamespace).await;

        let result = add_child.apply(&client).await;

        assert_eq!(catalog_object_ids(root).await, ["people"]);
        let error = result.unwrap_err().to_string();
        assert!(error.contains("Namespace not found"), "{error}");
    }

    #[rstest]
    #[case::create_table(TeamChange::CreateTable, &["people", "team", "team$child"])]
    #[case::declare_table(TeamChange::DeclareTable, &["people", "team", "team$child"])]
    #[case::register_table(TeamChange::RegisterTable, &["people", "team", "team$child"])]
    #[case::rename_table(TeamChange::RenameTableInto, &["team", "team$child"])]
    #[case::create_namespace(
        TeamChange::CreateChildNamespace,
        &["people", "team", "team$child"]
    )]
    #[tokio::test]
    async fn test_drop_namespace_with_concurrently_added_child(
        #[case] add_child: TeamChange,
        #[case] expected_object_ids: &[&str],
    ) {
        let temp_dir = TempStdDir::default();
        let root = temp_dir.to_str().unwrap();
        let client = create_team_changed_before_commit(root, add_child).await;

        let result = TeamChange::DropNamespace.apply(&client).await;

        assert_eq!(catalog_object_ids(root).await, expected_object_ids);
        let error = result.unwrap_err().to_string();
        assert!(error.contains("Namespace not empty"), "{error}");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_table_in_child_namespace(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, CreateTableRequest, ListTablesRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a child namespace
        let mut create_ns_req = CreateNamespaceRequest::new();
        create_ns_req.id = Some(vec!["ns1".to_string()]);
        dir_namespace.create_namespace(create_ns_req).await.unwrap();

        // Create a table in the child namespace
        let buffer = create_test_ipc_data();
        let mut create_table_req = CreateTableRequest::new();
        create_table_req.id = Some(vec!["ns1".to_string(), "table1".to_string()]);
        let result = dir_namespace
            .create_table(create_table_req, Bytes::from(buffer))
            .await;
        assert!(
            result.is_ok(),
            "Failed to create table in child namespace: {:?}",
            result.err()
        );

        // List tables in the namespace
        let list_req = ListTablesRequest {
            id: Some(vec!["ns1".to_string()]),
            page_token: None,
            limit: None,
            ..Default::default()
        };
        let result = dir_namespace.list_tables(list_req).await;
        assert!(result.is_ok());
        let tables = result.unwrap();
        assert_eq!(tables.tables.len(), 1);
        assert_eq!(tables.tables[0], "table1");

        // We refuse a name that a namespace holds, before we write any data.
        let taken = vec!["ns1".to_string(), "taken".to_string()];
        let mut create_ns_req = CreateNamespaceRequest::new();
        create_ns_req.id = Some(taken.clone());
        dir_namespace.create_namespace(create_ns_req).await.unwrap();
        let mut create_table_req = CreateTableRequest::new();
        create_table_req.id = Some(taken);
        let err = dir_namespace
            .create_table(create_table_req, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Table already exists"), "{err}");
        assert!(
            !dir_entry_names(temp_path)
                .iter()
                .any(|name| name.ends_with("_ns1$taken"))
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_describe_child_namespace(#[case] inline_optimization: bool) {
        use lance_namespace::models::{CreateNamespaceRequest, DescribeNamespaceRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a child namespace with properties
        let mut properties = std::collections::HashMap::new();
        properties.insert("key1".to_string(), "value1".to_string());

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        create_req.properties = Some(properties.clone());
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Describe the namespace
        let describe_req = DescribeNamespaceRequest {
            id: Some(vec!["ns1".to_string()]),
            ..Default::default()
        };
        let result = dir_namespace.describe_namespace(describe_req).await;
        assert!(
            result.is_ok(),
            "Failed to describe namespace: {:?}",
            result.err()
        );
        let response = result.unwrap();
        assert!(response.properties.is_some());
        assert_eq!(
            response.properties.unwrap().get("key1"),
            Some(&"value1".to_string())
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_table_in_missing_namespace_fails(#[case] inline_optimization: bool) {
        use lance_namespace::models::{CreateTableRequest, NamespaceExistsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // "ghost" is never created, so create_table must not silently orphan a table.
        let buffer = create_test_ipc_data();
        let mut create_table_req = CreateTableRequest::new();
        create_table_req.id = Some(vec!["ghost".to_string(), "table1".to_string()]);
        let result = dir_namespace
            .create_table(create_table_req, Bytes::from(buffer))
            .await;
        assert!(
            result.is_err(),
            "create_table into a missing namespace should fail"
        );

        // The failed create must not implicitly materialize the namespace either.
        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["ghost".to_string()]),
            ..Default::default()
        };
        assert!(
            dir_namespace.namespace_exists(exists_req).await.is_err(),
            "missing namespace should not be auto-created by a failed create_table"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_declare_table_in_missing_namespace_fails(#[case] inline_optimization: bool) {
        use lance_namespace::models::{DeclareTableRequest, NamespaceExistsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut declare_req = DeclareTableRequest::new();
        declare_req.id = Some(vec!["ghost".to_string(), "table1".to_string()]);
        let result = dir_namespace.declare_table(declare_req).await;
        assert!(
            result.is_err(),
            "declare_table into a missing namespace should fail"
        );

        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["ghost".to_string()]),
            ..Default::default()
        };
        assert!(
            dir_namespace.namespace_exists(exists_req).await.is_err(),
            "missing namespace should not be auto-created by a failed declare_table"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_namespace_exist_ok(#[case] inline_optimization: bool) {
        use lance_namespace::models::CreateNamespaceRequest;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Default (Create) mode still fails on the second attempt.
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        assert!(
            dir_namespace.create_namespace(create_req).await.is_err(),
            "default create mode should fail when the namespace already exists"
        );

        // ExistOk is idempotent.
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        create_req.mode = Some("exist_ok".to_string());
        assert!(
            dir_namespace.create_namespace(create_req).await.is_ok(),
            "exist_ok should succeed when the namespace already exists"
        );
    }

    /// The manifest hit for `exist_ok` can be a table. Only a real namespace
    /// entry may be reported as an idempotent success; a table must be
    /// rejected so callers don't assume `describe_namespace` will work.
    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_namespace_exist_ok_rejects_table_collision(
        #[case] inline_optimization: bool,
    ) {
        use lance_namespace::models::{
            CreateNamespaceRequest, DeclareTableRequest, DescribeNamespaceRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let id = vec!["same".to_string()];
        let mut declare_req = DeclareTableRequest::new();
        declare_req.id = Some(id.clone());
        dir_namespace.declare_table(declare_req).await.unwrap();

        // The object at this ID is a table, so there is no namespace to keep.
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(id.clone());
        create_req.mode = Some("exist_ok".to_string());
        let result = dir_namespace.create_namespace(create_req).await;
        assert!(
            result.is_err(),
            "a table collision must not report successful namespace creation: {result:?}"
        );

        // The table is untouched and still not a namespace.
        let mut describe_req = DescribeNamespaceRequest::new();
        describe_req.id = Some(id);
        assert!(
            dir_namespace
                .describe_namespace(describe_req)
                .await
                .is_err(),
            "the collision must not have materialized a namespace"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_create_namespace_overwrite_unsupported(#[case] inline_optimization: bool) {
        use lance_namespace::models::{CreateNamespaceRequest, NamespaceExistsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Overwrite of an existing namespace is rejected, not silently ignored.
        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["ns1".to_string()]);
        create_req.mode = Some("overwrite".to_string());
        assert!(
            dir_namespace.create_namespace(create_req).await.is_err(),
            "overwrite is unsupported and should error"
        );

        // The rejected overwrite must leave the existing namespace intact.
        let exists_req = NamespaceExistsRequest {
            id: Some(vec!["ns1".to_string()]),
            ..Default::default()
        };
        assert!(
            dir_namespace.namespace_exists(exists_req).await.is_ok(),
            "rejected overwrite must not drop the existing namespace"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_namespace_skip_missing(#[case] inline_optimization: bool) {
        use lance_namespace::models::DropNamespaceRequest;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Default (Fail) mode errors on a missing namespace.
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(vec!["ghost".to_string()]);
        assert!(
            dir_namespace.drop_namespace(drop_req).await.is_err(),
            "default drop mode should fail for a missing namespace"
        );

        // Skip mode turns the missing namespace into a successful no-op.
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(vec!["ghost".to_string()]);
        drop_req.mode = Some("skip".to_string());
        assert!(
            dir_namespace.drop_namespace(drop_req).await.is_ok(),
            "skip mode should succeed for a missing namespace"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_namespace_cascade_unsupported(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            CreateNamespaceRequest, DropNamespaceRequest, NamespaceExistsRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        let mut create_req = CreateNamespaceRequest::new();
        create_req.id = Some(vec!["parent".to_string(), "child".to_string()]);
        dir_namespace.create_namespace(create_req).await.unwrap();

        // Cascade on a non-empty namespace is rejected, not silently ignored.
        let mut drop_req = DropNamespaceRequest::new();
        drop_req.id = Some(vec!["parent".to_string()]);
        drop_req.behavior = Some("cascade".to_string());
        assert!(
            dir_namespace.drop_namespace(drop_req).await.is_err(),
            "cascade is unsupported and should error"
        );

        // The rejected cascade must not drop the namespace or its children.
        for id in [
            vec!["parent".to_string()],
            vec!["parent".to_string(), "child".to_string()],
        ] {
            let exists_req = NamespaceExistsRequest {
                id: Some(id.clone()),
                ..Default::default()
            };
            assert!(
                dir_namespace.namespace_exists(exists_req).await.is_ok(),
                "rejected cascade must not drop {:?}",
                id
            );
        }
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_concurrent_create_and_drop_single_instance(#[case] inline_optimization: bool) {
        use futures::future::join_all;
        use std::sync::Arc;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = Arc::new(
            DirectoryNamespaceBuilder::new(temp_path)
                .inline_optimization_enabled(inline_optimization)
                .build()
                .await
                .unwrap(),
        );

        // Initialize namespace first - create parent namespace to ensure __manifest table
        // is created before concurrent operations
        let mut create_ns_request = CreateNamespaceRequest::new();
        create_ns_request.id = Some(vec!["test_ns".to_string()]);
        dir_namespace
            .create_namespace(create_ns_request)
            .await
            .unwrap();

        let num_tables = 10;
        let mut handles = Vec::new();

        for i in 0..num_tables {
            let ns = dir_namespace.clone();
            let handle = async move {
                let table_name = format!("concurrent_table_{}", i);
                let table_id = vec!["test_ns".to_string(), table_name.clone()];
                let buffer = create_test_ipc_data();

                // Create table
                let mut create_request = CreateTableRequest::new();
                create_request.id = Some(table_id.clone());
                ns.create_table(create_request, Bytes::from(buffer))
                    .await
                    .unwrap_or_else(|e| panic!("Failed to create table {}: {}", table_name, e));

                // Drop table
                let mut drop_request = DropTableRequest::new();
                drop_request.id = Some(table_id);
                ns.drop_table(drop_request)
                    .await
                    .unwrap_or_else(|e| panic!("Failed to drop table {}: {}", table_name, e));

                Ok::<_, lance_core::Error>(())
            };
            handles.push(handle);
        }

        let results = join_all(handles).await;
        for result in results {
            assert!(result.is_ok(), "All concurrent operations should succeed");
        }

        // Verify all tables are dropped
        let mut request = ListTablesRequest::new();
        request.id = Some(vec!["test_ns".to_string()]);
        let response = dir_namespace.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0, "All tables should be dropped");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_concurrent_create_and_drop_multiple_instances(#[case] inline_optimization: bool) {
        use futures::future::join_all;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap().to_string();

        // Initialize namespace first with a single instance to ensure __manifest
        // table is created and parent namespace exists before concurrent operations
        let init_ns = DirectoryNamespaceBuilder::new(&temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();
        let mut create_ns_request = CreateNamespaceRequest::new();
        create_ns_request.id = Some(vec!["test_ns".to_string()]);
        init_ns.create_namespace(create_ns_request).await.unwrap();

        let num_tables = 10;
        let mut handles = Vec::new();

        for i in 0..num_tables {
            let path = temp_path.clone();
            let handle = async move {
                // Each task creates its own namespace instance
                let ns = DirectoryNamespaceBuilder::new(&path)
                    .inline_optimization_enabled(inline_optimization)
                    .build()
                    .await
                    .unwrap();

                let table_name = format!("multi_ns_table_{}", i);
                let table_id = vec!["test_ns".to_string(), table_name.clone()];
                let buffer = create_test_ipc_data();

                // Create table
                let mut create_request = CreateTableRequest::new();
                create_request.id = Some(table_id.clone());
                ns.create_table(create_request, Bytes::from(buffer))
                    .await
                    .unwrap_or_else(|e| panic!("Failed to create table {}: {}", table_name, e));

                // Drop table
                let mut drop_request = DropTableRequest::new();
                drop_request.id = Some(table_id);
                ns.drop_table(drop_request)
                    .await
                    .unwrap_or_else(|e| panic!("Failed to drop table {}: {}", table_name, e));

                Ok::<_, lance_core::Error>(())
            };
            handles.push(handle);
        }

        let results = join_all(handles).await;
        for result in results {
            assert!(result.is_ok(), "All concurrent operations should succeed");
        }

        // Verify with a fresh namespace instance
        let verify_ns = DirectoryNamespaceBuilder::new(&temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut request = ListTablesRequest::new();
        request.id = Some(vec!["test_ns".to_string()]);
        let response = verify_ns.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0, "All tables should be dropped");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_concurrent_create_then_drop_from_different_instance(
        #[case] inline_optimization: bool,
    ) {
        use futures::future::join_all;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap().to_string();

        // Initialize namespace first with a single instance to ensure __manifest
        // table is created and parent namespace exists before concurrent operations
        let init_ns = DirectoryNamespaceBuilder::new(&temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();
        let mut create_ns_request = CreateNamespaceRequest::new();
        create_ns_request.id = Some(vec!["test_ns".to_string()]);
        init_ns.create_namespace(create_ns_request).await.unwrap();

        let num_tables = 10;

        // Phase 1: Create all tables concurrently using separate namespace instances
        let mut create_handles = Vec::new();
        for i in 0..num_tables {
            let path = temp_path.clone();
            let handle = async move {
                let ns = DirectoryNamespaceBuilder::new(&path)
                    .inline_optimization_enabled(inline_optimization)
                    .build()
                    .await
                    .unwrap();

                let table_name = format!("cross_instance_table_{}", i);
                let table_id = vec!["test_ns".to_string(), table_name.clone()];
                let buffer = create_test_ipc_data();

                let mut create_request = CreateTableRequest::new();
                create_request.id = Some(table_id);
                ns.create_table(create_request, Bytes::from(buffer))
                    .await
                    .unwrap_or_else(|e| panic!("Failed to create table {}: {}", table_name, e));

                Ok::<_, lance_core::Error>(())
            };
            create_handles.push(handle);
        }

        let create_results = join_all(create_handles).await;
        for result in create_results {
            assert!(result.is_ok(), "All create operations should succeed");
        }

        // Phase 2: Drop all tables concurrently using NEW namespace instances
        let mut drop_handles = Vec::new();
        for i in 0..num_tables {
            let path = temp_path.clone();
            let handle = async move {
                let ns = DirectoryNamespaceBuilder::new(&path)
                    .inline_optimization_enabled(inline_optimization)
                    .build()
                    .await
                    .unwrap();

                let table_name = format!("cross_instance_table_{}", i);
                let table_id = vec!["test_ns".to_string(), table_name.clone()];

                let mut drop_request = DropTableRequest::new();
                drop_request.id = Some(table_id);
                ns.drop_table(drop_request)
                    .await
                    .unwrap_or_else(|e| panic!("Failed to drop table {}: {}", table_name, e));

                Ok::<_, lance_core::Error>(())
            };
            drop_handles.push(handle);
        }

        let drop_results = join_all(drop_handles).await;
        for result in drop_results {
            assert!(result.is_ok(), "All drop operations should succeed");
        }

        // Verify all tables are dropped
        let verify_ns = DirectoryNamespaceBuilder::new(&temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut request = ListTablesRequest::new();
        request.id = Some(vec!["test_ns".to_string()]);
        let response = verify_ns.list_tables(request).await.unwrap();
        assert_eq!(response.tables.len(), 0, "All tables should be dropped");
    }

    #[test]
    fn test_construct_full_uri_with_cloud_urls() {
        // Test S3-style URL with nested path (no trailing slash)
        let s3_result =
            ManifestNamespace::construct_full_uri("s3://bucket/path/subdir", "table.lance")
                .unwrap();
        assert_eq!(
            s3_result, "s3://bucket/path/subdir/table.lance",
            "S3 URL should correctly append table name to nested path"
        );

        // Test Azure-style URL with nested path (no trailing slash)
        let az_result =
            ManifestNamespace::construct_full_uri("az://container/path/subdir", "table.lance")
                .unwrap();
        assert_eq!(
            az_result, "az://container/path/subdir/table.lance",
            "Azure URL should correctly append table name to nested path"
        );

        // Test GCS-style URL with nested path (no trailing slash)
        let gs_result =
            ManifestNamespace::construct_full_uri("gs://bucket/path/subdir", "table.lance")
                .unwrap();
        assert_eq!(
            gs_result, "gs://bucket/path/subdir/table.lance",
            "GCS URL should correctly append table name to nested path"
        );

        // Test with deeper nesting
        let deep_result =
            ManifestNamespace::construct_full_uri("s3://bucket/a/b/c/d", "my_table.lance").unwrap();
        assert_eq!(
            deep_result, "s3://bucket/a/b/c/d/my_table.lance",
            "Deeply nested path should work correctly"
        );

        // Test with root-level path (single segment after bucket)
        let shallow_result =
            ManifestNamespace::construct_full_uri("s3://bucket", "table.lance").unwrap();
        assert_eq!(
            shallow_result, "s3://bucket/table.lance",
            "Single-level nested path should work correctly"
        );

        // Test that URLs with trailing slash already work (no regression)
        let trailing_slash_result =
            ManifestNamespace::construct_full_uri("s3://bucket/path/subdir/", "table.lance")
                .unwrap();
        assert_eq!(
            trailing_slash_result, "s3://bucket/path/subdir/table.lance",
            "URL with existing trailing slash should still work"
        );

        // Test that URLs with empty query string don't include trailing "?"
        // This is important because URL::to_string() can add "?" for empty queries
        let empty_query_result =
            ManifestNamespace::construct_full_uri("s3://bucket/path?", "table.lance").unwrap();
        assert_eq!(
            empty_query_result, "s3://bucket/path/table.lance",
            "URL with empty query string should not include trailing '?'"
        );

        // Test that URLs with actual query parameters have them stripped
        // (query parameters are not meaningful for storage paths)
        let query_param_result =
            ManifestNamespace::construct_full_uri("s3://bucket/path?param=value", "table.lance")
                .unwrap();
        assert_eq!(
            query_param_result, "s3://bucket/path/table.lance",
            "URL with query parameters should have them stripped"
        );
    }

    #[test]
    fn test_construct_full_uri_with_dollar_sign() {
        let result =
            ManifestNamespace::construct_full_uri("/tmp/root", "hash_workspace$test_table")
                .unwrap();

        assert!(
            result.ends_with("/tmp/root/hash_workspace$test_table"),
            "local file URI should preserve dollar signs without adding empty path segments: {}",
            result
        );
        assert!(
            !result.contains("//hash_workspace$test_table"),
            "local file URI should not add a double slash before table directory: {}",
            result
        );
    }

    #[test]
    fn test_construct_full_uri_with_nested_relative_location() {
        let result =
            ManifestNamespace::construct_full_uri("/tmp/root", "workspace/physical_table.lance")
                .unwrap();

        assert!(
            result.ends_with("/tmp/root/workspace/physical_table.lance"),
            "nested relative location should preserve path separators: {}",
            result
        );
        assert!(
            !result.contains("%2Fphysical_table.lance"),
            "nested relative location should not encode path separators: {}",
            result
        );
    }

    /// Test that concurrent create_table calls for the same table name don't
    /// create duplicate entries in the manifest. Uses two independent
    /// ManifestNamespace instances pointing at the same directory to simulate
    /// two separate OS processes racing on table creation. Copy-on-write rewrite
    /// retries ensure the second operation detects the duplicate after retrying
    /// against the latest data.
    #[tokio::test]
    async fn test_concurrent_create_table_no_duplicates() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        // Two independent namespace instances = two separate "processes"
        // sharing the same underlying filesystem directory.
        let ns1 = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(false)
            .build()
            .await
            .unwrap();
        let ns2 = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(false)
            .build()
            .await
            .unwrap();

        let buffer = create_test_ipc_data();

        let mut req1 = CreateTableRequest::new();
        req1.id = Some(vec!["race_table".to_string()]);
        let mut req2 = CreateTableRequest::new();
        req2.id = Some(vec!["race_table".to_string()]);

        // Launch both create_table calls concurrently
        let (result1, result2) = tokio::join!(
            ns1.create_table(req1, Bytes::from(buffer.clone())),
            ns2.create_table(req2, Bytes::from(buffer.clone())),
        );

        // Exactly one should succeed and one should fail
        let success_count = [&result1, &result2].iter().filter(|r| r.is_ok()).count();
        let failure_count = [&result1, &result2].iter().filter(|r| r.is_err()).count();
        assert_eq!(
            success_count, 1,
            "Exactly one create should succeed, got: result1={:?}, result2={:?}",
            result1, result2
        );
        assert_eq!(
            failure_count, 1,
            "Exactly one create should fail, got: result1={:?}, result2={:?}",
            result1, result2
        );

        // Verify only one table entry exists in the manifest
        let ns_check = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(false)
            .build()
            .await
            .unwrap();
        let mut list_request = ListTablesRequest::new();
        list_request.id = Some(vec![]);
        let response = ns_check.list_tables(list_request).await.unwrap();
        assert_eq!(
            response.tables.len(),
            1,
            "Should have exactly 1 table, found: {:?}",
            response.tables
        );
        assert_eq!(response.tables[0], "race_table");

        // Also verify describe_table works (no "found 2" error)
        let mut describe_request = DescribeTableRequest::new();
        describe_request.id = Some(vec!["race_table".to_string()]);
        let describe_result = ns_check.describe_table(describe_request).await;
        assert!(
            describe_result.is_ok(),
            "describe_table should not fail with duplicate entries: {:?}",
            describe_result
        );
    }

    // --- apply_pagination unit tests ---

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn test_apply_pagination_no_token_no_limit() {
        let mut n = names(&["b", "a", "c"]);
        let next = ManifestNamespace::apply_pagination(&mut n, None, None);
        assert_eq!(n, names(&["a", "b", "c"]));
        assert_eq!(next, None);
    }

    #[test]
    fn test_apply_pagination_limit_truncates_and_returns_token() {
        let mut n = names(&["c", "a", "b"]);
        let next = ManifestNamespace::apply_pagination(&mut n, None, Some(2));
        assert_eq!(n, names(&["a", "b"]));
        assert_eq!(next, Some("b".to_string()));
    }

    #[test]
    fn test_apply_pagination_limit_zero_returns_empty_no_token() {
        let mut n = names(&["a", "b", "c"]);
        let next = ManifestNamespace::apply_pagination(&mut n, None, Some(0));
        assert!(n.is_empty());
        assert_eq!(next, None);
    }

    #[test]
    fn test_apply_pagination_page_token_in_list() {
        // "b" is in the list; should start from "c" (strict >)
        let mut n = names(&["a", "b", "c", "d"]);
        let next = ManifestNamespace::apply_pagination(&mut n, Some("b".to_string()), None);
        assert_eq!(n, names(&["c", "d"]));
        assert_eq!(next, None);
    }

    #[test]
    fn test_apply_pagination_page_token_past_all_items() {
        let mut n = names(&["a", "b", "c"]);
        let next = ManifestNamespace::apply_pagination(&mut n, Some("z".to_string()), None);
        assert!(n.is_empty());
        assert_eq!(next, None);
    }

    #[test]
    fn test_apply_pagination_token_and_limit_combined() {
        let mut n = names(&["a", "b", "c", "d", "e"]);
        let next = ManifestNamespace::apply_pagination(&mut n, Some("b".to_string()), Some(2));
        assert_eq!(n, names(&["c", "d"]));
        assert_eq!(next, Some("d".to_string()));
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_add_columns(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            AddColumnsEntry, AlterTableAddColumnsRequest, DescribeTableRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a table with id and name columns
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Add a new column using SQL expression
        let mut new_col = AddColumnsEntry::new("doubled_id".to_string());
        new_col.expression = Some(Some("id * 2".to_string()));
        let mut add_request = AlterTableAddColumnsRequest::new(vec![new_col]);
        add_request.id = Some(vec!["test_table".to_string()]);

        let response = dir_namespace
            .alter_table_add_columns(add_request)
            .await
            .unwrap();
        // Version should have incremented
        assert!(response.version > 1);

        // Verify the column was added by describing the table with detailed metadata
        let mut describe_request = DescribeTableRequest::new();
        describe_request.id = Some(vec!["test_table".to_string()]);
        describe_request.load_detailed_metadata = Some(true);
        let describe_response = dir_namespace
            .describe_table(describe_request)
            .await
            .unwrap();
        assert!(describe_response.schema.is_some());

        let schema = describe_response.schema.unwrap();
        let field_names: Vec<&str> = schema.fields.iter().map(|f| f.name.as_str()).collect();
        assert!(
            field_names.contains(&"doubled_id"),
            "Column 'doubled_id' should exist after add_columns, got: {:?}",
            field_names
        );
    }

    /// Adding a column the table already has is a bad request, not a concurrent create.
    #[rstest]
    #[case::with_optimization(true, true)]
    #[case::without_optimization(false, true)]
    #[case::directory_only(false, false)]
    #[tokio::test]
    async fn test_alter_table_add_columns_existing_column(
        #[case] inline_optimization: bool,
        #[case] manifest_enabled: bool,
    ) {
        use lance_namespace::error::{ErrorCode, NamespaceError};
        use lance_namespace::models::{AddColumnsEntry, AlterTableAddColumnsRequest};

        let temp_dir = TempStdDir::default();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
            .inline_optimization_enabled(inline_optimization)
            .manifest_enabled(manifest_enabled)
            .build()
            .await
            .unwrap();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(create_test_ipc_data()))
            .await
            .unwrap();

        let mut new_col = AddColumnsEntry::new("id".to_string());
        new_col.expression = Some(Some("CAST(1 AS INT)".to_string()));
        let mut request = AlterTableAddColumnsRequest::new(vec![new_col]);
        request.id = Some(vec!["test_table".to_string()]);
        let err = dir_namespace
            .alter_table_add_columns(request)
            .await
            .unwrap_err();
        let lance_core::Error::Namespace { source, .. } = &err else {
            panic!("expected a namespace error, got {err:?}");
        };
        let code = source.downcast_ref::<NamespaceError>().map(|e| e.code());
        assert_eq!(code, Some(ErrorCode::InvalidInput), "{err}");
        assert!(
            err.to_string().contains("Column id already exists"),
            "{err}"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_add_columns_missing_id(#[case] inline_optimization: bool) {
        use lance_namespace::models::{AddColumnsEntry, AlterTableAddColumnsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Request without ID should fail
        let new_col = AddColumnsEntry::new("col".to_string());
        let request = AlterTableAddColumnsRequest::new(vec![new_col]);
        let result = dir_namespace.alter_table_add_columns(request).await;
        assert!(result.is_err(), "Should fail when table ID is missing");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_add_columns_nonexistent_table(#[case] inline_optimization: bool) {
        use lance_namespace::models::{AddColumnsEntry, AlterTableAddColumnsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Request with non-existent table should fail
        let new_col = AddColumnsEntry::new("col".to_string());
        let mut request = AlterTableAddColumnsRequest::new(vec![new_col]);
        request.id = Some(vec!["nonexistent".to_string()]);
        let result = dir_namespace.alter_table_add_columns(request).await;
        assert!(result.is_err(), "Should fail when table does not exist");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_alter_columns_rename(#[case] inline_optimization: bool) {
        use lance_namespace::models::{
            AlterColumnsEntry, AlterTableAlterColumnsRequest, DescribeTableRequest,
        };

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a table
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Rename the "name" column to "full_name"
        let mut entry = AlterColumnsEntry::new("name".to_string());
        entry.rename = Some(Some("full_name".to_string()));
        let mut alter_request = AlterTableAlterColumnsRequest::new(vec![entry]);
        alter_request.id = Some(vec!["test_table".to_string()]);

        let response = dir_namespace
            .alter_table_alter_columns(alter_request)
            .await
            .unwrap();
        assert!(response.version > 1);

        // Verify the column was renamed
        let mut describe_request = DescribeTableRequest::new();
        describe_request.id = Some(vec!["test_table".to_string()]);
        describe_request.load_detailed_metadata = Some(true);
        let describe_response = dir_namespace
            .describe_table(describe_request)
            .await
            .unwrap();
        assert!(describe_response.schema.is_some());

        let schema = describe_response.schema.unwrap();
        let field_names: Vec<&str> = schema.fields.iter().map(|f| f.name.as_str()).collect();
        assert!(
            field_names.contains(&"full_name"),
            "Column should be renamed to 'full_name', got: {:?}",
            field_names
        );
        assert!(
            !field_names.contains(&"name"),
            "Old column name 'name' should no longer exist, got: {:?}",
            field_names
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_alter_columns_missing_id(#[case] inline_optimization: bool) {
        use lance_namespace::models::{AlterColumnsEntry, AlterTableAlterColumnsRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let entry = AlterColumnsEntry::new("name".to_string());
        let request = AlterTableAlterColumnsRequest::new(vec![entry]);
        let result = dir_namespace.alter_table_alter_columns(request).await;
        assert!(result.is_err(), "Should fail when table ID is missing");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_drop_columns(#[case] inline_optimization: bool) {
        use lance_namespace::models::{AlterTableDropColumnsRequest, DescribeTableRequest};

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Create a table with id and name columns
        let buffer = create_test_ipc_data();
        let mut create_request = CreateTableRequest::new();
        create_request.id = Some(vec!["test_table".to_string()]);
        dir_namespace
            .create_table(create_request, Bytes::from(buffer))
            .await
            .unwrap();

        // Drop the "name" column
        let mut drop_request = AlterTableDropColumnsRequest::new(vec!["name".to_string()]);
        drop_request.id = Some(vec!["test_table".to_string()]);

        let response = dir_namespace
            .alter_table_drop_columns(drop_request)
            .await
            .unwrap();
        assert!(response.version > 1);

        // Verify the column was dropped
        let mut describe_request = DescribeTableRequest::new();
        describe_request.id = Some(vec!["test_table".to_string()]);
        describe_request.load_detailed_metadata = Some(true);
        let describe_response = dir_namespace
            .describe_table(describe_request)
            .await
            .unwrap();
        assert!(describe_response.schema.is_some());

        let schema = describe_response.schema.unwrap();
        let field_names: Vec<&str> = schema.fields.iter().map(|f| f.name.as_str()).collect();
        assert!(
            !field_names.contains(&"name"),
            "Column 'name' should have been dropped, got: {:?}",
            field_names
        );
        assert!(
            field_names.contains(&"id"),
            "Column 'id' should still exist, got: {:?}",
            field_names
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_drop_columns_missing_id(#[case] inline_optimization: bool) {
        use lance_namespace::models::AlterTableDropColumnsRequest;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let request = AlterTableDropColumnsRequest::new(vec!["col".to_string()]);
        let result = dir_namespace.alter_table_drop_columns(request).await;
        assert!(result.is_err(), "Should fail when table ID is missing");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_alter_table_drop_columns_nonexistent_table(#[case] inline_optimization: bool) {
        use lance_namespace::models::AlterTableDropColumnsRequest;

        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();

        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        let mut request = AlterTableDropColumnsRequest::new(vec!["col".to_string()]);
        request.id = Some(vec!["nonexistent".to_string()]);
        let result = dir_namespace.alter_table_drop_columns(request).await;
        assert!(result.is_err(), "Should fail when table does not exist");
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_drop_nested_table_removes_physical_data(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();
        let nested = std::path::Path::new(temp_path).join("outside/held");
        std::fs::create_dir_all(nested.join("_versions")).unwrap();
        std::fs::write(nested.join("_versions/1.manifest"), b"{}").unwrap();
        let mut ns_req = CreateNamespaceRequest::new();
        ns_req.id = Some(vec!["nested".to_string()]);
        dir_namespace.create_namespace(ns_req).await.unwrap();
        let mut req = RegisterTableRequest::new("outside/held".to_string());
        req.id = Some(vec!["nested".to_string(), "held".to_string()]);
        req.location = "outside/held".to_string();
        dir_namespace.register_table(req).await.unwrap();
        let mut drop_request = DropTableRequest::new();
        drop_request.id = Some(vec!["nested".to_string(), "held".to_string()]);
        dir_namespace.drop_table(drop_request).await.unwrap();
        assert!(!nested.exists());
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_real_writer_nested_location_drop_cleans_data(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        // Write a real lance dataset at outside/held using Dataset::write
        let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int64, false),
        ]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![std::sync::Arc::new(arrow::array::Int64Array::from(vec![
                1i64, 2, 3,
            ]))],
        )
        .unwrap();
        let reader = arrow::record_batch::RecordBatchIterator::new(vec![Ok(batch)], schema);
        let nested_uri = format!("{}/outside/held", temp_path);
        lance::dataset::Dataset::write(Box::new(reader), &nested_uri, None)
            .await
            .unwrap();

        let mut ns = CreateNamespaceRequest::new();
        ns.id = Some(vec!["n".to_string()]);
        dir_namespace.create_namespace(ns).await.unwrap();
        // Register + drop
        let mut req = RegisterTableRequest::new("outside/held".to_string());
        req.id = Some(vec!["n".to_string(), "held".to_string()]);
        dir_namespace.register_table(req).await.unwrap();
        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["n".to_string(), "held".to_string()]);
        dir_namespace.drop_table(drop).await.unwrap();
        assert!(
            !std::path::Path::new(&nested_uri).exists(),
            "nested data must be removed"
        );
    }

    #[rstest]
    #[case::with_optimization(true)]
    #[case::without_optimization(false)]
    #[tokio::test]
    async fn test_declare_unicode_name_drop_marker_clean(#[case] inline_optimization: bool) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .build()
            .await
            .unwrap();

        for name in ["plain", "räksmörgås", "growth%"] {
            let mut req = DeclareTableRequest::new();
            req.id = Some(vec![name.to_string()]);
            dir_namespace.declare_table(req).await.unwrap();
            let mut drop = DropTableRequest::new();
            drop.id = Some(vec![name.to_string()]);
            dir_namespace.drop_table(drop).await.unwrap();
            // List temp dir: only manifest + expected parents, no stray encoded marker
            let entries: Vec<_> = std::fs::read_dir(temp_path)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.file_name()))
                .collect();
            assert_eq!(
                entries.len(),
                1,
                "only __manifest should remain, got {:?}",
                entries
            );
        }
    }

    async fn write_single_column_dataset(uri: &str) {
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Int64, false),
        ]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow::array::Int64Array::from(vec![1i64]))],
        )
        .unwrap();
        let reader = arrow::record_batch::RecordBatchIterator::new(vec![Ok(batch)], schema);
        lance::dataset::Dataset::write(Box::new(reader), uri, None)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_registered_location_matches_construct_full_uri_canonicalization() {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .unwrap();

        // construct_full_uri maps `a//b` and `c/d//` to `a/b` and `c/d`, so write
        // the datasets there. `a%2Fb` stays a literal escaped-slash segment.
        for dir in ["a/b", "c/d", "a%2Fb"] {
            write_single_column_dataset(&format!("{temp_path}/{dir}")).await;
        }

        let mut ns_req = CreateNamespaceRequest::new();
        ns_req.id = Some(vec!["canon".to_string()]);
        dir_namespace.create_namespace(ns_req).await.unwrap();

        for (name, location) in [
            ("empty-segments", "a//b"),
            ("trailing-slashes", "c/d//"),
            ("escaped-slash", "a%2Fb"),
        ] {
            let mut req = RegisterTableRequest::new(location.to_string());
            req.id = Some(vec!["canon".to_string(), name.to_string()]);
            dir_namespace.register_table(req).await.unwrap();
        }

        let mut list = ListTablesRequest::new();
        list.id = Some(vec!["canon".to_string()]);
        list.include_declared = Some(false);
        let listed = dir_namespace.list_tables(list).await.unwrap();
        assert_eq!(
            listed.tables,
            vec!["empty-segments", "escaped-slash", "trailing-slashes"]
        );

        let mut describe = DescribeTableRequest::new();
        describe.id = Some(vec!["canon".to_string(), "empty-segments".to_string()]);
        describe.check_declared = Some(true);
        let described = dir_namespace.describe_table(describe).await.unwrap();
        assert_eq!(described.is_only_declared, Some(false));

        // Dropping the canonicalized location removes `a/b` and leaves the literal
        // `a%2Fb` directory untouched.
        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["canon".to_string(), "empty-segments".to_string()]);
        dir_namespace.drop_table(drop).await.unwrap();
        assert!(!std::path::Path::new(&format!("{temp_path}/a/b")).exists());
        assert!(std::path::Path::new(&format!("{temp_path}/a%2Fb")).exists());

        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["canon".to_string(), "trailing-slashes".to_string()]);
        dir_namespace.drop_table(drop).await.unwrap();
        assert!(!std::path::Path::new(&format!("{temp_path}/c/d")).exists());

        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["canon".to_string(), "escaped-slash".to_string()]);
        dir_namespace.drop_table(drop).await.unwrap();
        assert!(!std::path::Path::new(&format!("{temp_path}/a%2Fb")).exists());
    }

    #[rstest]
    #[case::same("t.lance", "t.lance", true)]
    #[case::normalized("t.lance", "./t.lance//", true)]
    #[case::parent("held/t.lance", "held", true)]
    #[case::child("t.lance", "t.lance/_versions", true)]
    #[case::unicode("räk's%/t.lance", "räk's%//./t.lance/", true)]
    #[case::sibling("t.lance", "t.lance-other", false)]
    #[case::escaped_slash("t.lance", "t.lance%2Fnested", false)]
    #[tokio::test]
    async fn test_drop_preserves_other_table(
        #[case] existing_location: &str,
        #[case] location: &str,
        #[case] overlaps: bool,
        #[values(true, false)] inline_optimization: bool,
    ) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();

        let uri = format!("{temp_path}/{existing_location}");
        let batch = record_batch!(("id", Int64, [1])).unwrap();
        for mode in [WriteMode::Create, WriteMode::Append] {
            let reader = arrow::record_batch::RecordBatchIterator::new(
                vec![Ok(batch.clone())],
                batch.schema(),
            );
            Dataset::write(
                reader,
                &uri,
                Some(WriteParams {
                    mode,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }
        let mut register = RegisterTableRequest::new(existing_location.to_string());
        register.id = Some(vec!["t".to_string()]);
        dir_namespace.register_table(register).await.unwrap();
        let mut namespace = CreateNamespaceRequest::new();
        namespace.id = Some(vec!["n".to_string()]);
        dir_namespace.create_namespace(namespace).await.unwrap();
        let alias_id = vec!["n".to_string(), "u".to_string()];
        let mut register = RegisterTableRequest::new(location.to_string());
        register.id = Some(alias_id.clone());
        dir_namespace.register_table(register).await.unwrap();
        let target = std::path::Path::new(temp_path).join(location);
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("keep.txt"), b"keep").unwrap();

        let mut drop = DropTableRequest::new();
        drop.id = Some(alias_id.clone());
        let result = dir_namespace.drop_table(drop).await;
        if overlaps {
            let error = result.unwrap_err();
            let lance_core::Error::Namespace { source, .. } = &error else {
                panic!("expected Namespace error, got {error}");
            };
            assert!(matches!(
                source.downcast_ref::<NamespaceError>(),
                Some(NamespaceError::InvalidInput { .. })
            ));
            assert!(error.to_string().contains("overlaps table 't'"), "{error}");
            assert!(target.join("keep.txt").exists());
            let mut drop = DropTableRequest::new();
            drop.id = Some(vec!["t".to_string()]);
            let error = dir_namespace.drop_table(drop).await.unwrap_err();
            assert!(
                error.to_string().contains("overlaps table 'n$u'"),
                "{error}"
            );
        } else {
            result.unwrap();
            assert!(!target.exists());
        }
        let mut exists = TableExistsRequest::new();
        exists.id = Some(alias_id);
        assert_eq!(dir_namespace.table_exists(exists).await.is_ok(), overlaps);

        let dataset = Dataset::open(&uri).await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
        // Reopen the namespace to verify the persisted catalog and original table.
        let reopened = DirectoryNamespaceBuilder::new(temp_path)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut exists = TableExistsRequest::new();
        exists.id = Some(vec!["t".to_string()]);
        reopened.table_exists(exists).await.unwrap();
    }

    #[rstest]
    #[case::catalog("__manifest")]
    #[case::normalized("./__manifest//")]
    #[case::catalog_data("__manifest/data")]
    #[case::catalog_versions("__manifest/_versions")]
    #[tokio::test]
    async fn test_drop_preserves_manifest_catalog(
        #[case] location: &str,
        #[values(true, false)] inline_optimization: bool,
    ) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .inline_optimization_enabled(inline_optimization)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut register = RegisterTableRequest::new(location.to_string());
        register.id = Some(vec!["danger".to_string()]);
        dir_namespace.register_table(register).await.unwrap();
        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["danger".to_string()]);
        let error = dir_namespace.drop_table(drop).await.unwrap_err();
        let lance_core::Error::Namespace { source, .. } = &error else {
            panic!("expected Namespace error, got {error}");
        };
        assert!(matches!(
            source.downcast_ref::<NamespaceError>(),
            Some(NamespaceError::InvalidInput { .. })
        ));
        assert!(error.to_string().contains("namespace catalog"), "{error}");

        let reopened = DirectoryNamespaceBuilder::new(temp_path)
            .dir_listing_enabled(false)
            .build()
            .await
            .unwrap();
        let mut exists = TableExistsRequest::new();
        exists.id = Some(vec!["danger".to_string()]);
        reopened.table_exists(exists).await.unwrap();
    }

    #[rstest]
    #[case::empty_location("")]
    #[case::dot_location(".")]
    #[tokio::test]
    async fn test_drop_rejects_root_equivalent_location(#[case] location: &str) {
        let temp_dir = TempStdDir::default();
        let temp_path = temp_dir.to_str().unwrap();
        let dir_namespace = DirectoryNamespaceBuilder::new(temp_path)
            .build()
            .await
            .unwrap();

        let mut ns_req = CreateNamespaceRequest::new();
        ns_req.id = Some(vec!["root".to_string()]);
        dir_namespace.create_namespace(ns_req).await.unwrap();

        let mut req = RegisterTableRequest::new(location.to_string());
        req.id = Some(vec!["root".to_string(), "danger".to_string()]);
        dir_namespace.register_table(req).await.unwrap();

        // Physical data that a root-directory delete would destroy.
        std::fs::write(std::path::Path::new(temp_path).join("keep.txt"), b"keep").unwrap();

        // Probing must not turn the whole listing into an error for these rows.
        let mut list = ListTablesRequest::new();
        list.id = Some(vec!["root".to_string()]);
        list.include_declared = Some(false);
        assert!(
            dir_namespace
                .list_tables(list)
                .await
                .unwrap()
                .tables
                .is_empty()
        );

        let mut drop = DropTableRequest::new();
        drop.id = Some(vec!["root".to_string(), "danger".to_string()]);
        let error = dir_namespace.drop_table(drop).await.unwrap_err();
        let message = error.to_string();
        assert!(message.contains("namespace root"), "{message}");

        // The manifest row and physical data must both survive the rejected drop.
        let mut exists = TableExistsRequest::new();
        exists.id = Some(vec!["root".to_string(), "danger".to_string()]);
        assert!(dir_namespace.table_exists(exists).await.is_ok());
        assert!(std::path::Path::new(temp_path).join("keep.txt").exists());
        assert!(std::path::Path::new(temp_path).join("__manifest").exists());
    }
}
