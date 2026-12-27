// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A read-only dataset view that reads only the root manifest at open and
//! reassembles the projection when a scan starts.

use std::sync::Arc;

use lance_core::{Error, Result};

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::scanner::Scanner;

/// A lazy, read-only [`Dataset`] view for grouped datasets.
///
/// [`Dataset::open`](crate::Dataset) reassembles every column group. This view
/// opens only the root manifest and loads the groups needed by each `scan`, so
/// a process that opens many wide tables does not pay for groups it never
/// reads. The view is read-only: do not use it for writes or maintenance.
pub struct LazyDataset {
    dataset: Dataset,
}

impl LazyDataset {
    /// Open `uri`, reading only the root manifest.
    pub async fn open(uri: &str) -> Result<Self> {
        let dataset = DatasetBuilder::from_uri(uri)
            .with_defer_column_groups()
            .load()
            .await?;
        Ok(Self { dataset })
    }

    pub fn schema(&self) -> &lance_core::datatypes::Schema {
        self.dataset.schema()
    }

    pub fn version(&self) -> u64 {
        self.dataset.manifest.version
    }

    /// Create a scanner for `columns`, loading only their groups.
    pub async fn scan(&self, columns: &[&str]) -> Result<Scanner> {
        if columns.is_empty() {
            return Err(Error::invalid_input(
                "a lazy scan needs at least one column",
            ));
        }
        let names = columns
            .iter()
            .map(|column| column.to_string())
            .collect::<Vec<_>>();
        let partial = self.dataset.load_projected_manifest(&names).await?;

        let mut dataset = self.dataset.clone();
        let mut manifest = partial;
        // Narrow the schema so a filter on a column outside the scan fails at
        // planning instead of being read as nulls from absent files.
        manifest.schema = manifest.schema.project(&names)?;
        dataset.manifest = Arc::new(manifest);
        let mut scanner = dataset.scan();
        scanner.project(columns)?;
        Ok(scanner)
    }

    /// Build a lazy view around a root-only dataset handle.
    pub(crate) fn from_dataset(dataset: Dataset) -> Self {
        Self { dataset }
    }

    /// Create a scanner for `columns` with a SQL filter.
    ///
    /// Filter columns must be part of `columns`; filtering a column outside the
    /// scan fails at planning.
    pub async fn scan_with_filter(&self, columns: &[&str], filter: &str) -> Result<Scanner> {
        let mut scanner = self.scan(columns).await?;
        scanner.filter(filter)?;
        Ok(scanner)
    }

    /// Number of visible rows; uses fragment row counts, not group files.
    pub async fn count_rows(&self) -> Result<usize> {
        self.dataset.count_rows(None).await
    }

    /// Underlying dataset, for tests and diagnostics.
    #[allow(dead_code)]
    pub(crate) fn dataset(&self) -> &Dataset {
        &self.dataset
    }
}
