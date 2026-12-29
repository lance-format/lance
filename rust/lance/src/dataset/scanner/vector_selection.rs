// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use tokio::sync::OnceCell;

use super::Scanner;
use crate::index::vector::{ResolvedVectorIndex, resolve_named_vector_index};
use crate::{Error, Result};

#[derive(Debug)]
pub(super) struct VectorIndexSelection {
    name: String,
    resolved: OnceCell<ResolvedVectorIndex>,
}

impl Scanner {
    /// Select one logical vector index for this scanner's vector search or vector filter.
    ///
    /// The name applies to either [`Self::nearest`] or a [`super::QueryFilter::Vector`] filter.
    /// When [`Self::distance_metric`] is omitted, the named index's metric is used,
    /// including for flat fallback over unindexed fragments or rows; an explicit metric
    /// must match the named index's metric.
    ///
    /// An empty name returns an error immediately. Missing indices, non-vector
    /// indices, column mismatches, metric mismatches, `use_index(false)`, and
    /// mismatched [`Self::with_index_segments`] UUIDs fail during planning,
    /// including scans that would return no rows. Calling this method without a
    /// vector query or vector filter also fails during planning.
    ///
    /// Empty or partial fragment coverage remains valid: uncovered fragments fall back
    /// to flat KNN using the named index's metric unless [`Self::fast_search`] is enabled.
    /// When an FTS prefilter ranks candidates via flat KNN, the named index is still
    /// validated and supplies the default metric. Without a name, Lance selects the first
    /// metric-compatible index in snapshot metadata order. Calling [`Self::nearest`] again
    /// retains this selection.
    ///
    /// ```
    /// # use arrow_array::Float32Array;
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset, query: &Float32Array) -> Result<()> {
    /// let mut scanner = dataset.scan();
    /// scanner.nearest("vector", query, 10)?;
    /// scanner.with_vector_index_name("vector_hnsw")?;
    /// let results = scanner.try_into_batch().await?;
    /// # let _ = results;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_vector_index_name(&mut self, index_name: impl Into<String>) -> Result<&mut Self> {
        let index_name = index_name.into();
        if index_name.is_empty() {
            return Err(Error::invalid_input("Vector index_name must not be empty"));
        }
        self.vector_index_selection = Some(Arc::new(VectorIndexSelection {
            name: index_name,
            resolved: OnceCell::new(),
        }));
        Ok(self)
    }

    pub(super) fn vector_index_name(&self) -> Option<&str> {
        self.vector_index_selection
            .as_ref()
            .map(|selection| selection.name.as_str())
    }

    pub(super) async fn named_vector_index(&self) -> Result<Option<&ResolvedVectorIndex>> {
        match &self.vector_index_selection {
            None => Ok(None),
            Some(selection) => selection
                .resolved
                .get_or_try_init(|| resolve_named_vector_index(&self.dataset, &selection.name))
                .await
                .map(Some),
        }
    }
}
