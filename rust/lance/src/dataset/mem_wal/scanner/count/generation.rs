// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{BooleanArray, RecordBatch};
use arrow_select::filter::filter_record_batch;
use lance_core::datatypes::Schema;
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use lance_file::reader::ReaderProjection;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::reader_projection_from_field_ids;
use lance_file::versions::v1::reader::FileReader as LegacyFileReader;
use lance_io::ReadBatchParams;
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_io::utils::read_struct_from_buf;
use lance_table::format::{
    DataFile, Fragment, Manifest, pb, populate_manifest_schema_dictionaries,
};
use lance_table::io::commit::commit_handler_from_url_and_store;
use lance_table::io::deletion::{deletion_file_path, read_deletion_file};
use object_store::path::Path;

use super::metadata::{CountFileMetadata, StagedTail, read_current, read_exact};
use super::page::{CountBatch, CountPageCache, read_projected_batch};
use super::{CountBudget, Reservation, exhausted};
use crate::session::Session;

pub(super) struct Generation {
    pub(super) store: Arc<ObjectStore>,
    pub(super) base: Path,
    pub(super) manifest: Manifest,
    _manifest_memory: Reservation,
}

pub(super) async fn scoped_store(
    uri: &str,
    session: &Session,
    params: Option<&ObjectStoreParams>,
) -> Result<(Arc<ObjectStore>, Path)> {
    let default = ObjectStoreParams::default();
    let (store, base) =
        ObjectStore::from_uri_and_params(session.store_registry(), uri, params.unwrap_or(&default))
            .await?;
    Ok((store.scoped_to(&base)?, base))
}

impl Generation {
    pub(super) async fn open(
        uri: &str,
        session: &Session,
        params: Option<&ObjectStoreParams>,
        budget: &Arc<CountBudget>,
    ) -> Result<Self> {
        budget.check_caller()?;
        let (store, base) = scoped_store(uri, session, params).await?;
        budget.check_caller()?;
        let handler = commit_handler_from_url_and_store(uri, &params.cloned(), &store).await?;
        budget.check_caller()?;
        let location = handler.resolve_latest_location(&base, &store).await?;
        budget.check_caller()?;
        let size = store.stat(&location.path).await?.size;
        let memory = budget.reserve(size.saturating_mul(128), "count generation manifest")?;
        let data = read_exact(&store, &location.path, 0..size, budget).await?;
        if data.len() < 20 || !data.ends_with(lance_file::format::MAGIC) {
            return Err(Error::corrupt_file(
                location.path,
                "invalid count generation manifest",
            ));
        }
        let foot = data.len() - 16;
        let position = u64::from_le_bytes(data[foot..foot + 8].try_into().unwrap());
        let position = usize::try_from(position)
            .ok()
            .filter(|offset| *offset <= foot - 4)
            .ok_or_else(|| Error::corrupt_file(location.path.clone(), "invalid manifest offset"))?;
        let mut manifest =
            read_struct_from_buf::<pb::Manifest, Manifest>(&data.slice(position..foot))?;
        if manifest.version != location.version {
            return Err(Error::corrupt_file(
                location.path,
                "count generation manifest version changed",
            ));
        }
        if manifest.schema.has_dictionary_types()
            && manifest.data_storage_format.version == ConcreteFileVersion::V1
        {
            let reader = StagedTail::whole(location.path, data);
            populate_manifest_schema_dictionaries(&mut manifest, &reader).await?;
        }
        Ok(Self {
            store,
            base,
            manifest,
            _manifest_memory: memory,
        })
    }

    pub(super) async fn open_rows<'a>(
        &'a self,
        projection: &[&str],
        budget: &'a Arc<CountBudget>,
    ) -> Result<Option<GenerationRows<'a>>> {
        let [fragment] = self.manifest.fragments.as_slice() else {
            if self.manifest.fragments.is_empty() {
                return Ok(None);
            }
            return Err(exhausted(
                "count requires a single fragment per WAL generation",
            ));
        };
        let [file] = fragment.files.as_slice() else {
            return Err(exhausted("count requires one data file per WAL generation"));
        };
        if !fragment.overlays.is_empty() || file.base_id.is_some() {
            return Err(exhausted(
                "count cannot bound generation overlays or external data files",
            ));
        }
        let path = Path::parse(format!("{}/data/{}", self.base, file.path))?;
        let schema = self.manifest.schema.project(projection)?;
        let (data, limit) = if file.file_version()? == ConcreteFileVersion::V1 {
            let legacy = LegacyRows::open(
                &self.store,
                &path,
                file,
                fragment,
                &self.manifest.schema,
                schema,
                budget,
            )
            .await?;
            let rows = legacy.reader.len() as u64;
            (FileRows::Legacy(legacy), rows)
        } else {
            let metadata = read_current(self.store.clone(), &path, budget).await?;
            let columns = file
                .fields
                .iter()
                .zip(file.column_indices.iter())
                .filter_map(|(&id, &column)| {
                    Some((u32::try_from(id).ok()?, u32::try_from(column).ok()?))
                })
                .collect::<BTreeMap<_, _>>();
            let projection =
                reader_projection_from_field_ids(metadata.data.version, &schema, &columns)?;
            let rows = metadata.data.num_rows;
            (
                FileRows::Current {
                    metadata,
                    projection,
                },
                rows,
            )
        };
        let deletions = if let Some(deletion) = &fragment.deletion_file {
            budget.check_caller()?;
            if deletion.base_id.is_some() {
                return Err(exhausted("count cannot bound an external deletion vector"));
            }
            let bytes = if let Some(inline) = &deletion.inline {
                inline.len() as u64
            } else {
                let path = deletion_file_path(&self.base, fragment.id, deletion);
                self.store.stat(&path).await?.size
            };
            let memory = budget.reserve(
                limit
                    .saturating_mul(32)
                    .saturating_add(bytes.saturating_mul(4)),
                "count generation deletion vector",
            )?;
            let vector = read_deletion_file(fragment.id, deletion, &self.base, &self.store).await?;
            Some((vector, memory))
        } else {
            None
        };
        Ok(Some(GenerationRows {
            store: &self.store,
            path,
            data,
            pages: CountPageCache::default(),
            deletions,
            offset: 0,
            limit,
            budget,
        }))
    }
}

pub(super) struct GenerationRows<'a> {
    store: &'a ObjectStore,
    path: Path,
    data: FileRows,
    pages: CountPageCache,
    deletions: Option<(DeletionVector, Reservation)>,
    offset: u64,
    limit: u64,
    budget: &'a Arc<CountBudget>,
}

enum FileRows {
    Current {
        metadata: CountFileMetadata,
        projection: ReaderProjection,
    },
    Legacy(LegacyRows),
}

struct LegacyRows {
    reader: LegacyFileReader,
    schema: Schema,
    file_size: u64,
    batch_id: i32,
    batch_offset: usize,
    _file_memory: Reservation,
}

impl LegacyRows {
    async fn open(
        store: &ObjectStore,
        path: &Path,
        file: &DataFile,
        fragment: &Fragment,
        schema: &Schema,
        projection: Schema,
        budget: &Arc<CountBudget>,
    ) -> Result<Self> {
        if projection
            .fields
            .iter()
            .any(|field| !field.children.is_empty())
        {
            return Err(exhausted("count cannot bound a nested legacy data page"));
        }
        budget.check_caller()?;
        let file_size = store.stat(path).await?.size;
        let memory = budget.reserve(
            file_size.saturating_mul(2),
            "count legacy file and page table",
        )?;
        let bytes = read_exact(store, path, 0..file_size, budget).await?;
        let staged = Arc::new(StagedTail::whole(path.clone(), bytes));
        let reader = LegacyFileReader::try_new_from_reader(
            path,
            staged,
            None,
            schema.clone(),
            fragment.id as u32,
            *file
                .fields
                .iter()
                .min()
                .ok_or_else(|| Error::corrupt_file(path.clone(), "empty legacy field list"))?,
            *file
                .fields
                .iter()
                .max()
                .ok_or_else(|| Error::corrupt_file(path.clone(), "empty legacy field list"))?,
            None,
        )
        .await?;
        Ok(Self {
            reader,
            schema: projection,
            file_size,
            batch_id: 0,
            batch_offset: 0,
            _file_memory: memory,
        })
    }

    async fn next(&mut self, budget: &Arc<CountBudget>) -> Result<(CountBatch, Reservation)> {
        let length = self.reader.num_rows_in_batch(self.batch_id);
        if self.batch_offset >= length {
            return Err(Error::execution(
                "legacy count read started after the row group",
            ));
        }
        let end = length.min(self.batch_offset + 1024);
        let rows = (end - self.batch_offset) as u64;
        let output_bytes = self.schema.fields.iter().fold(0u64, |total, field| {
            let field_type = field.data_type();
            let bytes = match field_type.primitive_width() {
                Some(width) => rows.saturating_mul(width as u64 + 1),
                None if field_type == arrow_schema::DataType::Boolean => rows,
                // A legacy strings page stores raw binary data, so the file
                // length bounds one projected array's payload.
                None => self
                    .file_size
                    .saturating_add(rows.saturating_add(1).saturating_mul(9)),
            };
            total.saturating_add(bytes)
        });
        let memory = budget.reserve(output_bytes.saturating_mul(2), "count legacy output")?;
        let mut columns = Vec::with_capacity(self.schema.fields.len());
        for field in &self.schema.fields {
            budget.check_caller()?;
            let projection = self.schema.project_by_ids(&[field.id], false);
            let batch = self
                .reader
                .read_batch(
                    self.batch_id,
                    ReadBatchParams::Range(self.batch_offset..end),
                    &projection,
                )
                .await?;
            columns.push(batch.column(0).clone());
        }
        if end == length {
            self.batch_id += 1;
            self.batch_offset = 0;
        } else {
            self.batch_offset = end;
        }
        let batch =
            RecordBatch::try_new(Arc::new(arrow_schema::Schema::from(&self.schema)), columns)?;
        Ok((
            CountBatch {
                batch,
                columns: Vec::new(),
            },
            memory,
        ))
    }
}

impl GenerationRows<'_> {
    pub(super) async fn next(&mut self) -> Result<Option<(CountBatch, Vec<Reservation>)>> {
        if self.offset == self.limit {
            return Ok(None);
        }
        let mut memory = Vec::new();
        let mut batch = match &mut self.data {
            FileRows::Current {
                metadata,
                projection,
            } => {
                read_projected_batch(
                    self.store,
                    &self.path,
                    metadata,
                    projection,
                    self.offset..self.limit.min(self.offset + 1024),
                    self.budget,
                    &mut self.pages,
                )
                .await?
            }
            FileRows::Legacy(legacy) => {
                let (batch, reservation) = legacy.next(self.budget).await?;
                memory.push(reservation);
                batch
            }
        };
        let start = self.offset;
        self.offset += batch.batch.num_rows() as u64;
        if let Some((deletion, _)) = &self.deletions {
            let bytes = (batch.batch.get_array_memory_size() as u64)
                .saturating_mul(2)
                .saturating_add(self.offset - start);
            memory.push(self.budget.reserve(bytes, "count deletion filter")?);
            let keep = (start..self.offset)
                .map(|row| !deletion.contains(row as u32))
                .collect::<Vec<_>>();
            batch.batch = filter_record_batch(&batch.batch, &BooleanArray::from(keep))?;
        }
        Ok(Some((batch, memory)))
    }
}
