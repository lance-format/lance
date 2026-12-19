// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use datafusion::physical_plan::ExecutionPlan;

use super::FilteredReadExec;
use crate::io::exec::column_width::{self, MeasuredWidths};
use crate::io::exec::read_budget::DecodedColumnWidths;
use crate::io::exec::utils::estimated_bytes_per_row;

impl FilteredReadExec {
    /// Copies read estimates to a rebuilt node for the same dataset snapshot.
    /// Field hints are matched at read time. The aggregate bytes per row used
    /// for statistics transfer only when the output schema is unchanged.
    /// If the snapshots cannot be matched, returns the rebuilt node unchanged.
    ///
    /// ```
    /// # use lance::io::exec::filtered_read::FilteredReadExec;
    /// # fn example(source: &FilteredReadExec, rebuilt: FilteredReadExec) -> FilteredReadExec {
    /// source.carry_read_estimates(rebuilt)
    /// # }
    /// ```
    pub fn carry_read_estimates(&self, mut rebuilt: Self) -> Self {
        if !column_width::same_snapshot(&self.dataset, &rebuilt.dataset) {
            return rebuilt;
        }
        rebuilt.decoded_column_widths = self.decoded_column_widths.clone();
        if rebuilt.schema() == self.schema() {
            rebuilt.bytes_per_row = self.bytes_per_row;
        }
        rebuilt
    }

    pub(super) fn carry_read_state(&self, mut rebuilt: Self) -> Self {
        rebuilt.accounted_batch_size = self.accounted_batch_size;
        self.carry_read_estimates(rebuilt)
    }

    /// Returns this node with widths measured by earlier reads folded in.
    ///
    /// Separate from [`Self::try_new`] because reading them is async. The plan and
    /// running stream are shared: this node stands in for the original.
    pub fn with_measured_widths(&self, measured: &MeasuredWidths) -> Self {
        Self {
            dataset: self.dataset.clone(),
            options: self.options.clone(),
            accounted_batch_size: self.accounted_batch_size,
            decoded_column_widths: self.decoded_column_widths.clone(),
            bytes_per_row: estimated_bytes_per_row(
                self.schema().as_ref(),
                self.dataset.schema(),
                measured,
            ),
            materialization_context: self.materialization_context.clone(),
            properties: self.properties.clone(),
            metrics: self.metrics.clone(),
            input: self.input.clone(),
            plan: self.plan.clone(),
            running_stream: self.running_stream.clone(),
        }
    }

    /// Returns the initial hints supplied to this node, excluding session measurements.
    /// Prefer [`Self::carry_read_estimates`] when rebuilding a node. It checks
    /// the snapshot and also preserves compatible statistics.
    ///
    /// ```
    /// # use lance::io::exec::filtered_read::FilteredReadExec;
    /// # fn example(source: &FilteredReadExec, rebuilt: FilteredReadExec) -> FilteredReadExec {
    /// let hints = source.decoded_column_widths();
    /// source.carry_read_estimates(rebuilt)
    /// # }
    /// ```
    pub fn decoded_column_widths(&self) -> Option<&Arc<DecodedColumnWidths>> {
        self.decoded_column_widths.as_ref()
    }

    /// Supply decoded column widths for this read's initial memory reservations.
    /// The session read budget prefers measured file widths when available and
    /// later uses decode feedback. A distributed caller sets the widths on the
    /// executor before execution.
    ///
    /// ```
    /// # use lance::dataset::scanner::DecodedColumnWidths;
    /// # use lance::io::exec::filtered_read::FilteredReadExec;
    /// # fn example(read: FilteredReadExec) -> lance::Result<FilteredReadExec> {
    /// let mut widths = DecodedColumnWidths::default();
    /// if let Some(field) = read.dataset().schema().field("payload") {
    ///     widths.insert(field, 2048.0)?;
    /// }
    /// Ok(read.with_decoded_column_widths(widths))
    /// # }
    /// ```
    pub fn with_decoded_column_widths(
        mut self,
        widths: impl Into<Arc<DecodedColumnWidths>>,
    ) -> Self {
        self.decoded_column_widths = Some(widths.into());
        self
    }
}
