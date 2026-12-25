// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Stable row identifiers read without populating a dataset cache.

use std::sync::Arc;

use arrow_array::{Array, RecordBatch, UInt64Array, cast::AsArray, types::UInt64Type};
use arrow_schema::DataType;
use futures::{TryStreamExt, stream::BoxStream};
use lance_core::{
    Error, ROW_ID, Result,
    datatypes::{Field, Schema},
    utils::tokio::MemoryOwned,
};
use lance_file::{reader::ReaderProjection, version::ConcreteFileVersion};
use lance_table::{
    format::{Fragment, ROW_ID_FIELD_ID, RowIdMeta},
    rowids::{RowIdSequence, read_row_ids},
};

use super::{Config, TrainingFile};

pub(super) enum RowIds {
    Address,
    Inline(Arc<MemoryOwned<RowIdSequence>>),
    Column {
        source: BoxStream<'static, Result<MemoryOwned<RecordBatch>>>,
        pending: Option<(Arc<MemoryOwned<RecordBatch>>, usize)>,
    },
}

impl RowIds {
    pub(super) async fn open(
        config: &Arc<MemoryOwned<Config>>,
        fragment: &Fragment,
    ) -> Result<Self> {
        let shared = config.value();
        if !shared.stable_row_ids {
            return Ok(Self::Address);
        }
        match &fragment.row_id_meta {
            Some(RowIdMeta::Inline(bytes)) => {
                let workspace = bytes
                    .len()
                    .checked_mul(64)
                    .and_then(|bytes| bytes.checked_add(65536))
                    .ok_or_else(|| Error::invalid_input("inline row ID workspace overflow"))?;
                let output = MemoryOwned::try_new(
                    shared.resources.scratch_memory_pool().as_ref(),
                    "index inline row ID sequence",
                    workspace,
                    || Ok(RowIdSequence::default()),
                )?;
                let bytes = bytes.clone();
                let expected = fragment.physical_rows;
                let output = output.into_cpu_task(shared.resources.scratch_memory_pool(), "index inline row ID decode", 4096, config.clone(), move |_| {
                    let sequence = read_row_ids(&bytes)?;
                    if expected.is_some_and(|rows| rows as u64 != sequence.len()) {
                        return Err(Error::corrupt_file_named("index_row_ids", format!("row ID sequence length={} differs from physical_rows={expected:?}", sequence.len())));
                    }
                    Ok(sequence)
                })?.await?;
                Ok(Self::Inline(Arc::new(output)))
            }
            Some(RowIdMeta::Column) => {
                let file = fragment.row_lineage_file(ROW_ID_FIELD_ID)?.ok_or_else(|| {
                    Error::corrupt_file_named("index_row_ids", "missing spilled row ID file")
                })?;
                if file.base_id.is_some()
                    || !matches!(file.file_version()?, ConcreteFileVersion::V2_2)
                {
                    return Err(Error::not_supported(
                        "bounded spilled row IDs require current local structural files",
                    ));
                }
                let physical = file
                    .fields
                    .iter()
                    .position(|id| *id == ROW_ID_FIELD_ID)
                    .and_then(|position| file.column_indices.get(position))
                    .and_then(|column| u32::try_from(*column).ok())
                    .ok_or_else(|| {
                        Error::corrupt_file_named(&file.path, "missing physical row ID column")
                    })?;
                let projection = Arc::new(
                    MemoryOwned::try_new(
                        shared.resources.scratch_memory_pool().as_ref(),
                        "index spilled row ID projection",
                        8192,
                        || {
                            let mut field = Field::new_arrow(ROW_ID, DataType::UInt64, false)?;
                            field.id = ROW_ID_FIELD_ID;
                            Ok(ReaderProjection {
                                schema: Arc::new(Schema {
                                    fields: vec![field],
                                    metadata: Default::default(),
                                }),
                                column_indices: vec![physical],
                            })
                        },
                    )?
                    .with_owner(config.clone())?,
                );
                let source = TrainingFile::open(config, file, projection).await?;
                if fragment
                    .physical_rows
                    .is_some_and(|rows| rows as u64 != source.num_rows())
                {
                    return Err(Error::corrupt_file_named(
                        &file.path,
                        "row ID column length differs from physical_rows",
                    ));
                }
                Ok(Self::Column {
                    source: source.into_stream(shared.window_rows),
                    pending: None,
                })
            }
            None => Err(Error::corrupt_file_named(
                "index_row_ids",
                format!("stable row IDs are missing for fragment_id={}", fragment.id),
            )),
        }
    }

    pub(super) async fn read(
        &mut self,
        config: &Config,
        start: u64,
        rows: usize,
    ) -> Result<Option<MemoryOwned<UInt64Array>>> {
        if matches!(self, Self::Address) {
            return Ok(None);
        }
        let bytes = rows
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(|| Error::invalid_input("row ID batch size overflow"))?;
        let output = MemoryOwned::try_new(
            config.resources.scratch_memory_pool().as_ref(),
            "index row ID batch",
            bytes,
            || Ok(None::<UInt64Array>),
        )?;
        let mut ids = Vec::<u64>::with_capacity(rows);
        match self {
            Self::Inline(sequence) => {
                let start = usize::try_from(start)
                    .map_err(|_| Error::invalid_input("row ID offset exceeds usize"))?;
                for row in 0..rows {
                    ids.push(sequence.value().get(start + row).ok_or_else(|| {
                        Error::corrupt_file_named(
                            "index_row_ids",
                            "inline row ID sequence is shorter than source rows",
                        )
                    })?);
                }
            }
            Self::Column { source, pending } => {
                while ids.len() < rows {
                    if pending.is_none() {
                        let batch = source.try_next().await?.ok_or_else(|| {
                            Error::corrupt_file_named(
                                "index_row_ids",
                                "row ID column is shorter than source rows",
                            )
                        })?;
                        if batch.value().num_rows() == 0 {
                            continue;
                        }
                        *pending = Some((Arc::new(batch), 0));
                    }
                    let (batch, offset) = pending
                        .as_mut()
                        .ok_or_else(|| Error::internal("lost pending row ID batch"))?;
                    let values = batch
                        .value()
                        .column(0)
                        .as_primitive_opt::<UInt64Type>()
                        .ok_or_else(|| {
                            Error::corrupt_file_named(
                                "index_row_ids",
                                "row ID column is not UInt64",
                            )
                        })?;
                    if values.null_count() != 0 {
                        return Err(Error::corrupt_file_named(
                            "index_row_ids",
                            "row ID column contains null values",
                        ));
                    }
                    let count = (rows - ids.len()).min(values.len() - *offset);
                    ids.extend_from_slice(&values.values()[*offset..*offset + count]);
                    *offset += count;
                    if *offset == values.len() {
                        *pending = None;
                    }
                }
            }
            Self::Address => {
                return Err(Error::internal(
                    "physical addresses unexpectedly entered stable row ID decoding",
                ));
            }
        }
        // The Vec's reservation transfers to the independently owned Arrow buffer.
        Ok(Some(output.try_map(|_| Ok(UInt64Array::from(ids)))?))
    }
}
