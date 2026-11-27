// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Error, Result, utils::bit::pad_bytes_u64};
use lance_io::traits::Writer as ObjectWriter;
use tokio::io::AsyncWriteExt;

use super::{PAD_BUFFER, PAGE_BUFFER_ALIGNMENT, StructuralFileSink, pbfile};

// Sidecar and resident page metadata mark deferred offsets until the tail is
// written. The marker cannot collide with a 64-byte-aligned physical offset.
pub(super) const DEFERRED_BUFFER_OFFSET: u64 = u64::MAX;

// Leave larger buffers in place so they do not consume the file's budget
// for clustering many small initialization reads.
const MAX_DEFERRED_BUFFER_SIZE: usize = 16 * 1024;

struct DeferredPageBuffer {
    column_index: u32,
    write_order: usize,
    bytes: Box<[u8]>,
    position: Option<u64>,
}

pub(super) struct PageBufferTail {
    byte_budget: usize,
    pending_aligned_bytes: usize,
    buffers: Vec<DeferredPageBuffer>,
}

impl PageBufferTail {
    pub(super) fn new(byte_budget: usize) -> Self {
        Self {
            byte_budget,
            pending_aligned_bytes: 0,
            buffers: Vec::new(),
        }
    }

    pub(super) fn defer(&mut self, column_index: u32, bytes: &[u8]) -> bool {
        if bytes.is_empty() || bytes.len() > MAX_DEFERRED_BUFFER_SIZE {
            return false;
        }
        let pending_aligned_bytes =
            self.pending_aligned_bytes + bytes.len().next_multiple_of(PAGE_BUFFER_ALIGNMENT);
        let entry_capacity = self.byte_budget.saturating_sub(pending_aligned_bytes)
            / size_of::<DeferredPageBuffer>();
        if self.buffers.len() >= entry_capacity || self.buffers.capacity() > entry_capacity {
            return false;
        }
        if self.buffers.len() == self.buffers.capacity() {
            let capacity = (self.buffers.capacity() * 2).max(4).min(entry_capacity);
            self.buffers.reserve_exact(capacity - self.buffers.len());
        }
        // An encoded buffer can be a slice of a much larger allocation.
        self.buffers.push(DeferredPageBuffer {
            column_index,
            write_order: self.buffers.len(),
            bytes: Box::from(bytes),
            position: None,
        });
        self.pending_aligned_bytes = pending_aligned_bytes;
        true
    }

    pub(super) fn pending_bytes(&self, position: u64) -> u64 {
        if self.pending_aligned_bytes == 0 {
            return 0;
        }
        self.pending_aligned_bytes as u64
            + pad_bytes_u64::<{ PAGE_BUFFER_ALIGNMENT as u64 }>(position)
    }

    pub(super) async fn flush(&mut self, writer: &mut Box<dyn ObjectWriter>) -> Result<()> {
        if self.pending_aligned_bytes == 0 {
            return Ok(());
        }
        self.buffers
            .sort_unstable_by_key(|buffer| (buffer.column_index, buffer.write_order));
        let padding =
            pad_bytes_u64::<{ PAGE_BUFFER_ALIGNMENT as u64 }>(writer.tell().await? as u64);
        writer.write_all(&PAD_BUFFER[..padding as usize]).await?;
        for buffer in &mut self.buffers {
            if buffer.position.is_none() {
                let position = writer.tell().await? as u64;
                StructuralFileSink::write_aligned_buffer_to(writer, &buffer.bytes).await?;
                self.pending_aligned_bytes -=
                    buffer.bytes.len().next_multiple_of(PAGE_BUFFER_ALIGNMENT);
                buffer.position = Some(position);
                buffer.bytes = Box::default();
            }
        }
        Ok(())
    }

    pub(super) fn relocate(
        &self,
        column_index: u32,
        pages: &mut [pbfile::column_metadata::Page],
    ) -> Result<()> {
        if self.buffers.is_empty() {
            return Ok(());
        }
        let first = self
            .buffers
            .partition_point(|buffer| buffer.column_index < column_index);
        let mut buffers = self.buffers[first..]
            .iter()
            .take_while(|buffer| buffer.column_index == column_index);
        // Spill preserves each column's page order, so staged slots are
        // encountered in the same order at both metadata destinations.
        for offset in pages.iter_mut().flat_map(|page| &mut page.buffer_offsets) {
            if *offset == DEFERRED_BUFFER_OFFSET {
                *offset = buffers
                    .next()
                    .and_then(|buffer| buffer.position)
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Deferred page buffer in column {column_index} has no written position"
                        ))
                    })?;
            }
        }
        if buffers.next().is_some() {
            return Err(Error::internal(format!(
                "Column {column_index} has deferred buffers without page metadata"
            )));
        }
        Ok(())
    }
}
