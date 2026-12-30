// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::UInt64Array;
use futures::TryStreamExt;

use super::restored_rows::snapshot_row_mask;
use super::{DatasetDelta, DeltaScanOptions, ROW_CREATED_AT_VERSION, RowChange};
use crate::{Error, Result};

/// Exact row-change counts for a resolved dataset version range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeltaChangeCounts {
    /// Rows inserted or revived in the range and live at the end.
    pub inserted: u64,
    /// Pre-existing rows updated in the range and live at the end.
    pub updated: u64,
    /// Rows live at the beginning and absent at the end.
    pub deleted: u64,
}

impl DatasetDelta {
    /// Count inserted, updated and deleted rows without reading user columns.
    ///
    /// Matches the corresponding delta row streams, not the number of write
    /// operations. Resolves the range once, including open-ended date windows.
    /// Nonzero endpoints must use stable row ids.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(ds: &Dataset) -> Result<()> {
    /// let counts = ds.delta().compared_against_version(1).build()?
    ///     .change_counts().await?;
    /// println!("{}", counts.inserted);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn change_counts(&self) -> Result<DeltaChangeCounts> {
        let (begin, end) = self.resolve_range().await?;
        let delta = self
            .base_dataset
            .delta()
            .with_begin_version(begin)
            .with_end_version(end)
            .build()?;
        let options = DeltaScanOptions::default().with_columns(std::iter::empty::<String>());
        let (mut upserts, comparison_begin) = delta
            .scan_rows_with_comparison(RowChange::Upserted, &options, begin, end)
            .await?;
        let mut counts = DeltaChangeCounts::default();
        while let Some(batch) = upserts.try_next().await? {
            if let Some(begin) = &comparison_begin {
                let inserted = snapshot_row_mask(begin, &batch, RowChange::Inserted)
                    .await?
                    .true_count() as u64;
                counts.inserted = counts
                    .inserted
                    .checked_add(inserted)
                    .ok_or_else(|| Error::internal("Delta change count overflow"))?;
                counts.updated = counts
                    .updated
                    .checked_add(batch.num_rows() as u64 - inserted)
                    .ok_or_else(|| Error::internal("Delta change count overflow"))?;
                continue;
            }
            let created = batch
                .column_by_name(ROW_CREATED_AT_VERSION)
                .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| Error::internal("Delta scan missing row creation versions"))?;
            // Both branches of the upsert filter exclude NULL creation versions.
            for version in created.iter().flatten() {
                let count = if version > begin {
                    &mut counts.inserted
                } else {
                    &mut counts.updated
                };
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| Error::internal("Delta change count overflow"))?;
            }
        }
        let mut deleted = delta.get_deleted_row_ids().await?;
        while let Some(batch) = deleted.try_next().await? {
            counts.deleted = counts
                .deleted
                .checked_add(batch.num_rows() as u64)
                .ok_or_else(|| Error::internal("Delta deleted count overflow"))?;
        }
        Ok(counts)
    }
}
