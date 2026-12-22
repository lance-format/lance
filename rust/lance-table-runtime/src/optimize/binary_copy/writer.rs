// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Sequential output writer state for the binary-copy compaction pipeline.

use std::sync::Arc;

use bytes::Bytes;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, PageInfo as DecPageInfo};
use lance_file::writer::FileWriter;
use lance_table::format::Fragment;

use super::pipeline::{CopyContext, FetchedUnit};
use super::seed_carry::OutputSeedAccumulator;
use super::{finalize_current_output_file, init_writer_if_necessary};

pub(super) struct WriterState<'c, 'd, 'o> {
    ctx: &'c CopyContext<'d>,
    out: &'o mut Vec<Fragment>,
    current_writer: Option<FileWriter>,
    current_filename: Option<String>,
    current_page_table: Vec<ColumnInfo>,
    col_pages: Vec<Vec<DecPageInfo>>,
    col_buffers: Vec<Vec<(u64, u64)>>,
    total_rows_in_current: u64,
    seed_acc: OutputSeedAccumulator,
}

impl<'c, 'd, 'o> WriterState<'c, 'd, 'o> {
    pub(super) fn new(
        ctx: &'c CopyContext<'d>,
        out: &'o mut Vec<Fragment>,
        column_count: usize,
    ) -> Self {
        Self {
            ctx,
            out,
            current_writer: None,
            current_filename: None,
            current_page_table: Vec::new(),
            col_pages: std::iter::repeat_with(Vec::new)
                .take(column_count)
                .collect(),
            col_buffers: vec![Vec::new(); column_count],
            total_rows_in_current: 0,
            seed_acc: OutputSeedAccumulator::default(),
        }
    }

    async fn flush_current(&mut self) -> Result<()> {
        init_writer_if_necessary(
            self.ctx.dataset,
            self.ctx.version,
            &mut self.current_writer,
            &mut self.current_filename,
        )
        .await?;
        let output_seeds = if self.ctx.carry_v1_seeds {
            self.seed_acc.finish(
                &self.ctx.schema,
                &self.ctx.index_rows_per_zone,
                self.ctx.unindexed_rows_per_zone,
            )?
        } else {
            self.seed_acc.clear();
            Vec::new()
        };
        let frag = finalize_current_output_file(
            &self.ctx.schema,
            self.ctx.version,
            &mut self.current_writer,
            &mut self.current_filename,
            &self.current_page_table,
            &mut self.col_pages,
            &mut self.col_buffers,
            self.total_rows_in_current,
            output_seeds,
        )
        .await?;
        self.current_writer = None;
        self.current_page_table.clear();
        for pages in &mut self.col_pages {
            pages.clear();
        }
        for buffers in &mut self.col_buffers {
            buffers.clear();
        }
        self.out.push(frag);
        self.total_rows_in_current = 0;
        Ok(())
    }

    async fn write_buffer(
        &mut self,
        size: u64,
        bytes_iter: &mut impl Iterator<Item = Bytes>,
        label: &str,
    ) -> Result<(u64, u64)> {
        let writer = self
            .current_writer
            .as_mut()
            .ok_or_else(|| Error::internal("binary copy output writer was not initialized"))?;
        let bytes = if size == 0 {
            None
        } else {
            Some(bytes_iter.next().ok_or_else(|| {
                Error::execution(format!(
                    "binary copy: missing {label} bytes while rewriting data file (expected size {size})"
                ))
            })?)
        };
        writer
            .write_external_buffer(bytes.as_deref().unwrap_or_default())
            .await
    }

    pub(super) async fn apply_unit(&mut self, unit: FetchedUnit) -> Result<()> {
        match unit {
            FetchedUnit::StartFile(column_infos) => {
                if self.current_page_table.is_empty() {
                    self.current_page_table = column_infos
                        .iter()
                        .map(|ci| ColumnInfo {
                            index: ci.index,
                            buffer_offsets_and_sizes: Arc::from(
                                Vec::<(u64, u64)>::new().into_boxed_slice(),
                            ),
                            page_infos: Arc::from(Vec::<DecPageInfo>::new().into_boxed_slice()),
                            encoding: ci.encoding.clone(),
                        })
                        .collect();
                }
            }
            FetchedUnit::PageBatch(spec, buffers, _guard) => {
                init_writer_if_necessary(
                    self.ctx.dataset,
                    self.ctx.version,
                    &mut self.current_writer,
                    &mut self.current_filename,
                )
                .await?;
                let mut bytes_iter = buffers.into_iter();
                for (local_idx, buffer_count) in spec.buffer_counts.iter().enumerate() {
                    let page_idx = spec.page_start + local_idx;
                    let page = &spec.col_info.page_infos[page_idx];
                    let mut new_offsets = Vec::with_capacity(*buffer_count);
                    for (buffer_idx, (_, size)) in page.buffer_offsets_and_sizes.iter().enumerate()
                    {
                        let label = format!(
                            "page buffer (column {}, page {page_idx}, buffer {buffer_idx})",
                            spec.col_idx
                        );
                        new_offsets.push(self.write_buffer(*size, &mut bytes_iter, &label).await?);
                    }
                    self.col_pages[spec.col_idx].push(DecPageInfo {
                        num_rows: page.num_rows,
                        priority: page.priority + self.total_rows_in_current,
                        encoding: page.encoding.clone(),
                        buffer_offsets_and_sizes: Arc::from(new_offsets.into_boxed_slice()),
                    });
                }
                drop(_guard);
            }
            FetchedUnit::ColumnBufferBatch(spec, buffers, _guard) => {
                init_writer_if_necessary(
                    self.ctx.dataset,
                    self.ctx.version,
                    &mut self.current_writer,
                    &mut self.current_filename,
                )
                .await?;
                let mut bytes_iter = buffers.into_iter();
                for (local_idx, (_, size)) in spec.col_info.buffer_offsets_and_sizes
                    [spec.buf_start..spec.buf_end]
                    .iter()
                    .enumerate()
                {
                    let label = format!(
                        "column buffer (column {}, buffer {})",
                        spec.col_idx,
                        spec.buf_start + local_idx
                    );
                    let buffer = self.write_buffer(*size, &mut bytes_iter, &label).await?;
                    self.col_buffers[spec.col_idx].push(buffer);
                }
                drop(_guard);
            }
            FetchedUnit::FileSeeds(seeds, num_rows, _guard) => {
                drop(_guard);
                self.seed_acc.push(seeds);
                self.total_rows_in_current += num_rows;
                if self.total_rows_in_current >= self.ctx.max_rows_per_file {
                    self.flush_current().await?;
                }
            }
        }
        Ok(())
    }

    pub(super) async fn finish(&mut self) -> Result<()> {
        if self.total_rows_in_current > 0 {
            self.flush_current().await?;
        }
        Ok(())
    }
}
