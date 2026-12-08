// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical writers for the column files of a fragment.

use arrow_array::RecordBatch;
use lance_core::datatypes::Schema;
use lance_core::utils::tracing::{AUDIT_MODE_CREATE, AUDIT_TYPE_DATA, TRACE_FILE_AUDIT};
use lance_core::{Error, Result};
use lance_table::format::{ColumnGroupDestination, ColumnGroupPlacement, Fragment};
use tracing::info;

use super::{GenericWriter, PRIMARY_BASE_ID, SeedCollector, TargetBaseInfo};
use crate::Table;

/// Resolve registered group destinations while keeping the operation's existing bindings.
pub async fn resolve_column_group_bases(
    table: &Table,
    placement: &ColumnGroupPlacement,
    bases: &mut Vec<TargetBaseInfo>,
) -> Result<()> {
    for id in placement.groups.iter().filter_map(|group| group.base_id) {
        if bases.iter().any(|base: &TargetBaseInfo| base.base_id == id) {
            continue;
        }
        let base = table.manifest.base_paths.get(&id).ok_or_else(|| {
            Error::invalid_input(format!("Column group references unregistered base ID {id}"))
        })?;
        bases.push(TargetBaseInfo {
            base_id: id,
            object_store: table.object_store(Some(id)).await?,
            base_dir: base.extract_path(table.state.session.store_registry())?,
            is_dataset_root: base.is_dataset_root,
        });
    }
    Ok(())
}

pub(super) struct ColumnWriteGroup {
    pub(super) schema: Schema,
    columns: Vec<String>,
    pub(super) destination: ColumnGroupDestination,
    seeds: SeedCollector,
}

pub(super) struct ColumnWriteGroups {
    pub(super) groups: Vec<ColumnWriteGroup>,
    registered_bases: Vec<TargetBaseInfo>,
}

impl ColumnWriteGroups {
    pub(super) async fn try_new(
        table: &Table,
        placement: ColumnGroupPlacement,
        schema: &Schema,
        target_bases: Option<&[TargetBaseInfo]>,
        seeds: &mut SeedCollector,
    ) -> Result<Self> {
        let mut registered_bases = target_bases.unwrap_or_default().to_vec();
        resolve_column_group_bases(table, &placement, &mut registered_bases).await?;
        let groups = placement
            .resolve_groups_for_schema(schema)
            .into_iter()
            .map(|(ids, destination)| {
                let schema = schema.project_by_ids(&ids, true);
                let columns = schema
                    .fields
                    .iter()
                    .map(|field| field.name.clone())
                    .collect();
                let seeds = seeds.take_for_schema(&schema);
                ColumnWriteGroup {
                    schema,
                    columns,
                    destination,
                    seeds,
                }
            })
            .collect::<Vec<_>>();
        if groups.is_empty() {
            return Err(Error::invalid_input(
                "Column group placement requires at least one column in the write schema",
            ));
        }
        Ok(Self {
            groups,
            registered_bases,
        })
    }

    pub(super) fn registered_bases(&self) -> &[TargetBaseInfo] {
        &self.registered_bases
    }

    pub(super) fn output_base<'a>(
        &'a self,
        destination: ColumnGroupDestination,
        default_base: Option<&'a TargetBaseInfo>,
    ) -> Result<Option<&'a TargetBaseInfo>> {
        match destination {
            ColumnGroupDestination::Inherit => {
                Ok(default_base.filter(|base| base.base_id != PRIMARY_BASE_ID))
            }
            ColumnGroupDestination::Primary => Ok(None),
            ColumnGroupDestination::Registered(id) => self
                .registered_bases
                .iter()
                .find(|base| base.base_id == id)
                .map(Some)
                .ok_or_else(|| Error::internal(format!("Column group base {id} was not resolved"))),
        }
    }
}

pub(super) enum FragmentWriter {
    Single(Box<dyn GenericWriter>),
    ColumnGroups(Vec<Box<dyn GenericWriter>>),
}

impl FragmentWriter {
    pub(super) async fn write(
        &mut self,
        batches: &[RecordBatch],
        flush_last: bool,
        seeds: &mut SeedCollector,
        groups: Option<&mut ColumnWriteGroups>,
    ) -> Result<()> {
        match self {
            Self::Single(writer) => {
                write_batches(writer.as_mut(), batches, flush_last, seeds).await
            }
            Self::ColumnGroups(writers) => {
                let groups = groups.ok_or_else(|| Error::internal("Missing column group plan"))?;
                for (group, writer) in groups.groups.iter_mut().zip(writers) {
                    let projected = batches
                        .iter()
                        .map(|batch| {
                            let arrow_schema = batch.schema();
                            let indices = group
                                .columns
                                .iter()
                                .map(|name| arrow_schema.index_of(name))
                                .collect::<std::result::Result<Vec<_>, _>>()?;
                            batch.project(&indices)
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    write_batches(writer.as_mut(), &projected, flush_last, &mut group.seeds)
                        .await?;
                }
                Ok(())
            }
        }
    }

    /// Return physical bytes written and the largest estimated encoded file size.
    pub(super) async fn file_sizes(&mut self) -> Result<(u64, u64)> {
        let files = match self {
            Self::Single(writer) => std::slice::from_mut(writer),
            Self::ColumnGroups(writers) => writers,
        };
        let mut bytes = 0_u64;
        let mut largest = 0;
        for writer in files {
            let position = writer.tell().await?;
            bytes = bytes
                .checked_add(position)
                .ok_or_else(|| Error::internal("Fragment data size overflows u64"))?;
            let file_size = position
                .checked_add(writer.pending_encoded_bytes(position))
                .ok_or_else(|| Error::internal("Encoded data file size overflows u64"))?;
            largest = largest.max(file_size);
        }
        Ok((bytes, largest))
    }

    /// Track each completed file immediately so a later failure can reclaim it.
    pub(super) async fn finish(
        &mut self,
        fragment: &mut Fragment,
        seeds: &mut SeedCollector,
        groups: Option<&mut ColumnWriteGroups>,
    ) -> Result<u32> {
        match self {
            Self::Single(writer) => finish_file(writer.as_mut(), seeds, fragment).await,
            Self::ColumnGroups(writers) => {
                let groups = groups.ok_or_else(|| Error::internal("Missing column group plan"))?;
                let mut rows = None;
                for (group, writer) in groups.groups.iter_mut().zip(writers) {
                    let written = finish_file(writer.as_mut(), &mut group.seeds, fragment).await?;
                    if rows.is_some_and(|expected| expected != written) {
                        return Err(Error::internal(
                            "Column group files reported different row counts",
                        ));
                    }
                    rows = Some(written);
                }
                rows.ok_or_else(|| Error::internal("Column group fragment has no output files"))
            }
        }
    }
}

async fn write_batches(
    writer: &mut dyn GenericWriter,
    batches: &[RecordBatch],
    flush_last: bool,
    seeds: &mut SeedCollector,
) -> Result<()> {
    if flush_last {
        let (last, prefix) = batches
            .split_last()
            .ok_or_else(|| Error::internal("Empty fragment writer batch chunk"))?;
        if !prefix.is_empty() {
            writer.write(prefix).await?;
        }
        writer.prepare_for_flush();
        writer.write(std::slice::from_ref(last)).await?;
    } else {
        writer.write(batches).await?;
    }
    for batch in batches {
        seeds.observe(batch)?;
    }
    Ok(())
}

async fn finish_file(
    writer: &mut dyn GenericWriter,
    seeds: &mut SeedCollector,
    fragment: &mut Fragment,
) -> Result<u32> {
    seeds.flush(writer).await?;
    let (rows, data_file) = writer.finish().await?;
    info!(target: TRACE_FILE_AUDIT, mode=AUDIT_MODE_CREATE, r#type=AUDIT_TYPE_DATA, path = &data_file.path);
    fragment.files.push(data_file);
    Ok(rows)
}
