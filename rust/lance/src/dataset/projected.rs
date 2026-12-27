// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A read-only dataset view that loads only the column groups it projects.
//!
//! [`Dataset::open`](crate::Dataset) reassembles every column group so that all
//! existing code sees a complete manifest. That is the right default, but a
//! narrow query on a wide table still pays for every group. A
//! [`ProjectedDataset`] opens the root manifest plus only the groups that serve
//! its projection; scans are restricted to those columns. It is read-only: do
//! not use it for writes, maintenance, or scans that need other columns.

use std::collections::HashSet;
use std::sync::Arc;

use lance_core::Result;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::scanner::Scanner;

/// A projection-scoped, read-only [`Dataset`] view.
pub struct ProjectedDataset {
    dataset: Dataset,
    columns: Arc<Vec<String>>,
    fields: Arc<HashSet<i32>>,
}

impl ProjectedDataset {
    /// Open `uri`, loading only the column groups needed for `columns`.
    ///
    /// `columns` must be top-level field names. The resulting view can only
    /// scan fields listed here; it is not a general-purpose dataset handle.
    pub async fn open(uri: &str, columns: &[&str]) -> Result<Self> {
        let columns = normalize_columns(columns)?;
        let dataset = DatasetBuilder::from_uri(uri)
            .with_column_projection(columns.clone())
            .load()
            .await?;
        Self::from_dataset(dataset, columns)
    }

    /// Build a projected view around a dataset that was loaded with
    /// [`DatasetBuilder::with_column_projection`].
    ///
    /// The dataset must already be projection-scoped: its manifest only has the
    /// files and schema needed for `columns`. Use
    /// [`DatasetBuilder::load_projected`] to build this in one step.
    pub(crate) fn from_dataset(dataset: Dataset, columns: Vec<String>) -> Result<Self> {
        let fields = columns
            .iter()
            .map(|column| {
                dataset
                    .schema()
                    .field(column)
                    .map(|field| field.id)
                    .ok_or_else(|| {
                        lance_core::Error::invalid_input(format!(
                            "projection column '{column}' is not a top-level field"
                        ))
                    })
            })
            .collect::<Result<HashSet<_>>>()?;
        Ok(Self {
            dataset,
            columns: Arc::new(columns),
            fields: Arc::new(fields),
        })
    }

    pub fn schema(&self) -> &lance_core::datatypes::Schema {
        self.dataset.schema()
    }

    /// The columns this view is allowed to scan.
    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    /// Create a scanner restricted to `columns`, which must be a subset of the
    /// projection this view was opened with.
    pub fn scan(&self, columns: &[&str]) -> Result<Scanner> {
        let allowed: HashSet<&str> = self.columns.iter().map(String::as_str).collect();
        for column in columns {
            if !allowed.contains(column) {
                return Err(lance_core::Error::invalid_input(format!(
                    "column '{column}' is outside this projected dataset's columns {:?}",
                    self.columns
                )));
            }
        }
        // Scan against a schema narrowed to the projection. The files already
        // only cover these fields; narrowing the schema makes a filter on a
        // non-projected column fail during planning instead of silently reading
        // nulls.
        let mut dataset = self.dataset.clone();
        let mut manifest = (*dataset.manifest).clone();
        manifest.schema = manifest.schema.project(&self.columns)?;
        dataset.manifest = Arc::new(manifest);
        let mut scanner = dataset.scan();
        scanner.project(columns)?;
        Ok(scanner)
    }

    /// Create a scanner for `columns` with a SQL filter.
    ///
    /// Filter columns must be part of the projection; filtering a column
    /// outside it fails during planning instead of reading absent files as
    /// nulls.
    pub fn scan_with_filter(&self, columns: &[&str], filter: &str) -> Result<Scanner> {
        let mut scanner = self.scan(columns)?;
        scanner.filter(filter)?;
        Ok(scanner)
    }

    /// Number of visible rows. Uses fragment row counts, so it does not need
    /// files for columns outside the projection.
    pub async fn count_rows(&self) -> Result<usize> {
        self.dataset.count_rows(None).await
    }

    /// The projection field ids, for diagnostics.
    pub fn field_ids(&self) -> &HashSet<i32> {
        &self.fields
    }

    /// Underlying dataset, for tests and for callers that need the object
    /// store. Do not run writes or non-projected scans through it.
    #[allow(dead_code)]
    pub(crate) fn dataset(&self) -> &Dataset {
        &self.dataset
    }
}

/// Validate and normalize a projection column list.
pub(crate) fn normalize_columns(columns: &[&str]) -> Result<Vec<String>> {
    if columns.is_empty() {
        return Err(lance_core::Error::invalid_input(
            "a projected dataset needs at least one column",
        ));
    }
    Ok(columns.iter().map(|column| column.to_string()).collect())
}
