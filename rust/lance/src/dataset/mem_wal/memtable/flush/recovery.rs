// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Validate and reuse a recovered Blob target without changing its files.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter};
use futures::{Stream, TryStreamExt, stream};
use lance_core::datatypes::{Field, LANCE_FIELD_ID_KEY, Schema};
use lance_core::{Error, Result, is_system_column};
use lance_file::reader::{CachedFileMetadata, FileReader};
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::utils::CachedFileSize;

use super::{Dataset, MemTable, MemTableFlusher};
use crate::blob::logical_to_prepared_blob_schema;
use crate::dataset::DATA_DIR;
use crate::dataset::mem_wal::reconcile::{Plan, relax_struct_children, without_field_id};
use crate::dataset::mem_wal::wal::WalTailer;
use crate::dataset::mem_wal::{
    MemTableDataTarget, TOMBSTONE, arrow_schema_with_field_ids, relax_non_pk_nullability,
    schema_with_tombstone, tombstone_field,
};

fn reserved_file_conflict(error: &Error, destination: &Path) -> bool {
    if let Error::InvalidInput { source, .. } = error
        && let Some(lance_io::storage::Error::AlreadyExists { path, .. }) =
            source.downcast_ref::<lance_io::storage::Error>()
    {
        return path == destination.as_ref();
    }
    false
}

fn local_system_field(name: &str) -> bool {
    name == TOMBSTONE || is_system_column(name)
}

fn without_local_system_ids(schema: &SchemaRef) -> SchemaRef {
    if !schema.fields().iter().any(|field| {
        local_system_field(field.name()) && field.metadata().contains_key(LANCE_FIELD_ID_KEY)
    }) {
        return schema.clone();
    }
    let fields: Vec<_> = schema
        .fields()
        .iter()
        .map(|field| {
            if field.name() == TOMBSTONE {
                Arc::new(tombstone_field())
            } else if is_system_column(field.name()) {
                Arc::new(without_field_id(field))
            } else {
                field.clone()
            }
        })
        .collect();
    Arc::new(arrow_schema::Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ))
}

fn prepared_schema(schema: &Schema, pk_columns: &[String]) -> Result<SchemaRef> {
    let arrow = schema_with_tombstone(&arrow_schema_with_field_ids(schema));
    let storage = relax_non_pk_nullability(&without_local_system_ids(&arrow), pk_columns);
    Ok(Arc::new(logical_to_prepared_blob_schema(&storage)?))
}

fn conform(batch: &RecordBatch, target: &SchemaRef, pk_columns: &[String]) -> Result<RecordBatch> {
    if batch.schema().as_ref() == target.as_ref() {
        return Ok(batch.clone());
    }
    let source = without_local_system_ids(&batch.schema());
    Plan::resolve(&source, target, pk_columns)?.apply(batch)
}

fn check_projection(
    reference: &RecordBatch,
    candidate: &RecordBatch,
    visible_schema: &SchemaRef,
    pk_columns: &[String],
    target: &str,
) -> Result<()> {
    let reference_schema = reference.schema();
    let same_fields = reference_schema.fields() == visible_schema.fields();
    let bridge = if same_fields {
        reference_schema
    } else {
        // A generation may assign its own ids for unstamped fields. Match
        // through the writer's schema, allowing the temporary struct to omit
        // a required child that the latest projection no longer needs.
        Arc::new(relax_struct_children(&reference_schema))
    };
    let projected = conform(candidate, &bridge, pk_columns)?;
    let equal = if same_fields {
        projected.columns() == reference.columns()
    } else {
        let expected = conform(reference, visible_schema, pk_columns)?;
        let projected = conform(&projected, visible_schema, pk_columns)?;
        projected.columns() == expected.columns()
    };
    if !equal {
        return Err(Error::invalid_input(format!(
            "reserved generation {target} would lose replayed row values under its stored schema"
        )));
    }
    Ok(())
}

pub(super) fn index_build_view(dataset: &Dataset) -> Dataset {
    let manifest = dataset.manifest();
    if manifest.index_section.is_none()
        && manifest
            .fragments
            .iter()
            .all(|fragment| fragment.deletion_file.is_none())
    {
        return dataset.clone();
    }
    // Train against all physical rows and keep uncommitted derivatives out
    // of both cache layers for the actual immutable input snapshot.
    let mut data_only = manifest.clone();
    data_only.index_section = None;
    for fragment in Arc::make_mut(&mut data_only.fragments) {
        fragment.deletion_file = None;
    }
    let session = Arc::new(dataset.session().with_cache_identity(None));
    let view = dataset.table_view().with_manifest_view(Arc::new(data_only));
    let (mut state, manifest, refs) = view.into_parts();
    state.set_session(session.table_session.clone());
    Dataset::from_table(
        lance_table_runtime::Table::from_parts(state, manifest, refs),
        session,
    )
}

/// The schema that decides which replayed values a generation must preserve.
pub(super) struct ReplaySchema<'a> {
    base: Option<&'a Dataset>,
    visible: SchemaRef,
}

impl MemTableFlusher {
    pub(super) async fn validate_replay_schema<'a>(
        &self,
        base: Option<&'a Dataset>,
        memtable: &MemTable,
        pk_columns: &[String],
        epoch: u64,
    ) -> Result<Option<ReplaySchema<'a>>> {
        if memtable.replayed_target().is_none() {
            return Ok(None);
        }
        let staged = without_local_system_ids(memtable.schema());
        let visible = match base {
            Some(base) => prepared_schema(base.schema(), pk_columns)?,
            None => staged.clone(),
        };

        // A stale owner may already have projected away a value. Check the
        // original WAL before it can write or reuse a generation.
        if visible.fields() != staged.fields() {
            self.validate_projection(memtable, pk_columns, epoch, &visible, staged, &visible)
                .await?;
        }
        Ok(Some(ReplaySchema { base, visible }))
    }

    pub(super) async fn check_existing_generation_schema(
        &self,
        dataset: &Dataset,
        memtable: &MemTable,
        replay_schema: &ReplaySchema<'_>,
        pk_columns: &[String],
        epoch: u64,
    ) -> Result<()> {
        let staged = prepared_schema(dataset.schema(), pk_columns)?;
        let visible = &replay_schema.visible;
        if staged.fields() == memtable.schema().fields() || staged.fields() == visible.fields() {
            return Ok(());
        }
        // The memtable may already have discarded a required child that the
        // stored schema still has. Project the original WAL into both schemas.
        self.validate_projection(
            memtable,
            pk_columns,
            epoch,
            memtable.schema(),
            staged,
            visible,
        )
        .await
    }

    async fn validate_projection(
        &self,
        memtable: &MemTable,
        pk_columns: &[String],
        epoch: u64,
        reference: &SchemaRef,
        staged: SchemaRef,
        visible: &SchemaRef,
    ) -> Result<()> {
        self.replayed_batches(
            memtable,
            pk_columns,
            epoch,
            reference.clone(),
            staged,
            visible.clone(),
        )
        .try_for_each(|_| std::future::ready(Ok(())))
        .await
    }

    pub(super) async fn recover_reserved_file(
        &self,
        memtable: &MemTable,
        pk_columns: &[String],
        epoch: u64,
        attempted_version: ConcreteFileVersion,
        replay_schema: &ReplaySchema<'_>,
        conflict: Error,
    ) -> Result<Dataset> {
        let target = memtable.target().expect("replayed target was recorded");
        let path = target.generation_path(&self.base_path, &self.dir_id, &self.shard_id);
        let destination = path
            .clone()
            .join(DATA_DIR)
            .join(target.data_file_name.as_str());
        if !reserved_file_conflict(&conflict, &destination) {
            return Err(conflict);
        }
        self.manifest_store.check_fenced(epoch).await?;
        let scheduler = ScanScheduler::new(
            self.object_store.clone(),
            SchedulerConfig::max_bandwidth(&self.object_store),
        );
        let file = scheduler
            .open_file(&destination, &CachedFileSize::unknown())
            .await?;
        let winner = FileReader::read_all_metadata(&file)
            .await
            .map_err(|error| {
                if matches!(
                    error,
                    Error::CorruptFile { .. }
                        | Error::InvalidInput { .. }
                        | Error::VersionConflict { .. }
                ) || matches!(&error, Error::IO { source, .. } if source.is::<prost::DecodeError>())
                {
                    Error::invalid_input(format!(
                        "{conflict}; invalid reserved file metadata: {error}"
                    ))
                } else {
                    error
                }
            })?;
        if winner.num_rows != memtable.row_count() as u64 {
            return Err(Error::invalid_input(format!(
                "reserved generation {path} has {} physical rows in {} and does not match {} replayed rows",
                winner.num_rows,
                target.data_file_name,
                memtable.row_count()
            )));
        }

        let restage = Restage {
            flusher: self,
            uri: self.path_to_uri(&path),
            destination,
            winner,
            memtable,
            target,
            pk_columns,
            visible: &replay_schema.visible,
            epoch,
        };
        let mut checked = Vec::new();
        if restage.winner.version == attempted_version {
            checked.push(memtable.schema().clone());
        }
        let replay = memtable
            .replayed_target()
            .expect("replayed target was recorded");
        for schema in std::iter::once(memtable.schema())
            .chain(std::iter::once(&replay_schema.visible))
            .chain(&replay.schemas)
        {
            if let Some(dataset) = restage.try_schema(schema.clone(), &mut checked).await? {
                return Ok(dataset);
            }
        }
        if let Some(base) = replay_schema.base {
            const PAGE_SIZE: usize = 32;
            let mut offset = 0;
            loop {
                let versions = base
                    .versions_with_options(offset, Some(PAGE_SIZE), true)
                    .await?;
                for version in &versions {
                    let historical = match base.checkout_version(version.version).await {
                        Ok(dataset) => dataset,
                        Err(Error::NotFound { .. } | Error::VersionNotFound { .. }) => continue,
                        Err(error) => return Err(error),
                    };
                    let schema = prepared_schema(historical.schema(), pk_columns)?;
                    if let Some(dataset) = restage.try_schema(schema, &mut checked).await? {
                        return Ok(dataset);
                    }
                }
                if versions.len() < PAGE_SIZE {
                    break;
                }
                offset += versions.len();
            }
        }
        Err(Error::invalid_input(format!(
            "{conflict}; no recorded WAL or committed base schema could verify the reserved file"
        )))
    }

    fn replayed_batches(
        &self,
        memtable: &MemTable,
        pk_columns: &[String],
        epoch: u64,
        reference_schema: SchemaRef,
        staged_schema: SchemaRef,
        visible_schema: SchemaRef,
    ) -> impl Stream<Item = Result<RecordBatch>> + use<> {
        let tailer = Arc::new(WalTailer::new(
            self.object_store.clone(),
            self.base_path.clone(),
            &self.dir_id,
            self.shard_id,
        ));
        let target = memtable
            .target()
            .expect("replayed target was recorded")
            .clone();
        let replay = memtable
            .replayed_target()
            .expect("replayed target was recorded");
        let pk_columns = pk_columns.to_vec();
        let expected = memtable.row_count();
        let entries = stream::try_unfold(
            (replay.positions.clone().into_iter(), 0_usize),
            move |(mut positions, mut rows)| {
                let tailer = tailer.clone();
                let target = target.clone();
                let pk_columns = pk_columns.clone();
                let reference_schema = reference_schema.clone();
                let staged_schema = staged_schema.clone();
                let visible_schema = visible_schema.clone();
                async move {
                    let Some(position) = positions.next() else {
                        if rows != expected {
                            return Err(Error::invalid_input(format!(
                                "reserved generation {} read {rows} WAL rows, expected {expected}",
                                target.generation
                            )));
                        }
                        return Ok(None);
                    };
                    let entry = tailer.read_entry(position).await?.ok_or_else(|| {
                        Error::invalid_input(format!(
                            "missing WAL entry {position} during reserved file recovery"
                        ))
                    })?;
                    if entry.writer_epoch > epoch {
                        return Err(Error::fenced_by_peer(format!(
                            "WAL recovery entry {position} has epoch {} newer than {epoch}",
                            entry.writer_epoch
                        )));
                    }
                    if entry.batches.is_empty()
                        && entry.generation.is_none()
                        && entry.target.is_none()
                    {
                        return Ok(Some((Vec::new(), (positions, rows))));
                    }
                    if entry.target.as_ref() != Some(&target)
                        || entry.generation != Some(target.generation)
                        || entry.writer_epoch < target.creator_epoch
                    {
                        return Err(Error::invalid_input(format!(
                            "WAL entry {position} does not belong to reserved generation {}",
                            target.generation
                        )));
                    }
                    let mut batches = Vec::with_capacity(entry.batches.len());
                    for source in entry.batches {
                        let staged = conform(&source, &staged_schema, &pk_columns)?;
                        let reference = conform(&source, &reference_schema, &pk_columns)?;
                        check_projection(
                            &reference,
                            &staged,
                            &visible_schema,
                            &pk_columns,
                            &target.generation_dir,
                        )?;
                        rows += staged.num_rows();
                        batches.push(staged);
                    }
                    if rows > expected {
                        return Err(Error::invalid_input(format!(
                            "reserved generation {} read {rows} WAL rows, expected {expected}",
                            target.generation
                        )));
                    }
                    Ok(Some((batches, (positions, rows))))
                }
            },
        );
        entries
            .map_ok(|entry| stream::iter(entry.into_iter().map(Ok::<_, Error>)))
            .try_flatten()
    }
}

struct Restage<'a> {
    flusher: &'a MemTableFlusher,
    uri: String,
    destination: Path,
    winner: CachedFileMetadata,
    memtable: &'a MemTable,
    target: &'a MemTableDataTarget,
    pk_columns: &'a [String],
    visible: &'a SchemaRef,
    epoch: u64,
}

impl Restage<'_> {
    async fn try_schema(
        &self,
        schema: SchemaRef,
        checked: &mut Vec<SchemaRef>,
    ) -> Result<Option<Dataset>> {
        let schema = without_local_system_ids(&schema);
        if checked.contains(&schema) {
            return Ok(None);
        }
        let candidate = Schema::try_from(schema.as_ref())?;
        if !same_field_layout(&candidate.fields, &self.winner.file_schema.fields) {
            return Ok(None);
        }
        checked.push(schema.clone());
        self.flusher.manifest_store.check_fenced(self.epoch).await?;
        let batches = self.flusher.replayed_batches(
            self.memtable,
            self.pk_columns,
            self.epoch,
            self.memtable.schema().clone(),
            schema.clone(),
            self.visible.clone(),
        );
        let batches: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            batches.map_err(Into::into),
        ));
        match self
            .flusher
            .write_generation(
                &self.uri,
                Some(&self.target.data_file_name),
                self.winner.version,
                batches,
            )
            .await
        {
            Ok(dataset) => Ok(Some(dataset)),
            Err(error) if reserved_file_conflict(&error, &self.destination) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

// Blob children use different physical representations in WAL and data
// files. Filter candidates by the enclosing field and the other field paths;
// the byte comparison still verifies every payload and descriptor field.
fn same_field_layout(candidate: &[Field], existing: &[Field]) -> bool {
    let user_fields = |fields: &[Field]| {
        fields
            .iter()
            .filter(|field| !local_system_field(&field.name))
            .count()
    };
    user_fields(candidate) == user_fields(existing)
        && candidate
            .iter()
            .filter(|field| !local_system_field(&field.name))
            .zip(
                existing
                    .iter()
                    .filter(|field| !local_system_field(&field.name)),
            )
            .all(|(w, r)| {
                w.id == r.id
                    && w.name == r.name
                    && if w.is_blob() || w.is_blob_v2() {
                        r.is_blob() || r.is_blob_v2()
                    } else {
                        same_field_layout(&w.children, &r.children)
                    }
            })
}
