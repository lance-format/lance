// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use lance_core::{Error, Result};
use lance_io::{
    spill::{Spill, SpillResources, SpillStore},
    traits::{Reader, Writer},
};
use prost::{Message, encoding::message};
use tokio::io::AsyncWriteExt;

use crate::format::pbfile::column_metadata::Page;

pub(super) struct ResourceMetadata {
    pub(super) resources: Arc<dyn SpillResources>,
    pub(super) leases: Vec<Box<dyn Send + Sync>>,
    pub(super) spill: Option<MetadataSpill>,
}

impl ResourceMetadata {
    pub(super) fn retain(&mut self, stage: &str, bytes: usize) -> Result<()> {
        self.leases.push(self.resources.reserve(stage, bytes)?);
        Ok(())
    }
}

pub(super) struct MetadataSpill {
    store: Arc<dyn SpillStore>,
    backing: Option<(Box<dyn Writer>, Box<dyn Spill>)>,
    ranges: Vec<Vec<Range<u64>>>,
    position: u64,
}

impl MetadataSpill {
    pub(super) fn new(store: Arc<dyn SpillStore>) -> Self {
        Self {
            store,
            backing: None,
            ranges: Vec::new(),
            position: 0,
        }
    }

    pub(super) fn initialize(&mut self, num_columns: usize) {
        self.ranges.resize_with(num_columns, Vec::new);
    }

    pub(super) async fn append(
        &mut self,
        column: usize,
        page: &Page,
        resources: &Arc<dyn SpillResources>,
        leases: &mut Vec<Box<dyn Send + Sync>>,
    ) -> Result<()> {
        // ColumnMetadata.pages has field number 2. Store the complete repeated
        // field so finalization can copy its wire bytes without rehydrating pages.
        const PAGES_FIELD: u32 = 2;
        let size = message::encoded_len(PAGES_FIELD, page);
        let _encoded = resources.reserve("serialize spilled page metadata", size)?;
        let ranges = &mut self.ranges[column];
        let extends_range = ranges
            .last()
            .is_some_and(|range| range.end == self.position);
        if !extends_range {
            leases.push(resources.reserve("page metadata spill range", 128)?);
        }

        let mut bytes = Vec::with_capacity(size);
        message::encode(PAGES_FIELD, page, &mut bytes);
        if self.backing.is_none() {
            self.backing = Some(self.store.new_spill().await?);
        }
        let (writer, _) = self
            .backing
            .as_mut()
            .ok_or_else(|| Error::internal("page metadata spill has no writer"))?;
        let end = self
            .position
            .checked_add(size as u64)
            .ok_or_else(|| Error::invalid_input("page metadata spill offset overflow"))?;
        writer.write_all(&bytes).await?;
        if let Some(range) = ranges.last_mut().filter(|range| range.end == self.position) {
            range.end = end;
        } else {
            ranges.push(self.position..end);
        }
        self.position = end;
        Ok(())
    }

    pub(super) async fn seal(&mut self) -> Result<Option<SpilledPages>> {
        let Some((mut writer, spill)) = self.backing.take() else {
            return Ok(None);
        };
        Writer::shutdown(writer.as_mut()).await?;
        Ok(Some(SpilledPages {
            reader: spill.reader().await?,
            ranges: std::mem::take(&mut self.ranges),
        }))
    }
}

pub(super) struct SpilledPages {
    reader: Box<dyn Reader>,
    ranges: Vec<Vec<Range<u64>>>,
}

impl SpilledPages {
    pub(super) async fn copy_column(&self, column: usize, writer: &mut dyn Writer) -> Result<u64> {
        const COPY_BYTES: u64 = 64 * 1024;
        let mut copied = 0;
        for range in &self.ranges[column] {
            let mut start = range.start;
            while start < range.end {
                let end = start.saturating_add(COPY_BYTES).min(range.end);
                let bytes = self.reader.get_range_u64(start..end).await?;
                if bytes.len() as u64 != end - start {
                    return Err(Error::io("short read from page metadata spill"));
                }
                writer.write_all(&bytes).await?;
                copied += end - start;
                start = end;
            }
        }
        Ok(copied)
    }
}

/// Includes the page protobuf, its retained Vec entries, and a second copy
/// during column serialization. The encoder's batch allowance covers building
/// the page's temporary metadata before this charge is acquired.
pub(super) fn resident_page_bytes(page: &Page) -> Result<usize> {
    page.encoded_len()
        .checked_add(page.buffer_offsets.len().saturating_mul(32))
        .and_then(|bytes| bytes.checked_mul(4))
        .and_then(|bytes| bytes.checked_add(512))
        .ok_or_else(|| Error::invalid_input("resident page metadata size overflow"))
}
