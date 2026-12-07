// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use crate::index::IndexEntry;
use lance_index::IndexCriteria;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::{DocumentGranularity, is_inverted_details_type};

use super::{
    ResolvedFtsField, load_segment_details, load_segments, resolve_fts_field,
    resolve_fts_field_by_id,
};
use crate::index::DatasetIndexExt;
use crate::index::field_dependencies::input_field_ids;
use crate::index::scalar::fetch_index_details;
use crate::{Dataset, Error, Result};

/// The logical index remains bound even when execution searches no indexed segments.
#[derive(Debug)]
pub(crate) struct ResolvedFtsIndex {
    pub field: ResolvedFtsField,
    pub segments: Arc<[IndexEntry]>,
    pub details: InvertedIndexDetails,
}

impl ResolvedFtsIndex {
    pub fn validate_target(
        &self,
        dataset: &Dataset,
        column: &str,
        document_granularity: DocumentGranularity,
    ) -> Result<()> {
        let field = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
        if field.final_field_id != self.field.final_field_id
            || document_granularity != self.field.document_granularity
        {
            return Err(Error::invalid_input(format!(
                "FTS index '{}' at dataset version {} indexes column '{}' with {:?} document \
                 granularity, but the query requests column '{column}' with {document_granularity:?}",
                self.segments[0].metadata.name,
                dataset.version_id(),
                self.field.canonical_path,
                self.field.document_granularity,
            )));
        }
        Ok(())
    }
}

pub(crate) async fn resolve_named_fts_index(
    dataset: &Dataset,
    index_name: &str,
) -> Result<ResolvedFtsIndex> {
    if index_name.is_empty() {
        return Err(Error::invalid_input("FTS index_name must not be empty"));
    }
    let segments = dataset.load_indices_by_name(index_name).await?;
    let first = segments.first().ok_or_else(|| {
        Error::invalid_input(format!(
            "FTS index '{index_name}' does not exist at dataset version {}",
            dataset.version_id()
        ))
    })?;
    for segment in &segments {
        if let Some(details) = &segment.metadata.index_details
            && !is_inverted_details_type(&details.type_url)
        {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.metadata.uuid, details.type_url
            )));
        }
        if !segment.metadata.declares_same_fields(&first.metadata) {
            return Err(Error::invalid_input(format!(
                "FTS index '{index_name}' has inconsistent fields across segments {} and {}",
                first.metadata.uuid, segment.metadata.uuid
            )));
        }
    }
    let inputs = input_field_ids(&first.metadata)?;
    let [field_id] = inputs.as_ref() else {
        return Err(Error::invalid_input(format!(
            "FTS index '{index_name}' must have one input field, got {inputs:?}"
        )));
    };
    let field = resolve_fts_field_by_id(dataset.schema(), *field_id, DocumentGranularity::Row)?;
    for segment in &segments {
        let details =
            fetch_index_details(dataset, &field.canonical_path, &segment.metadata).await?;
        if !is_inverted_details_type(&details.type_url) {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.metadata.uuid, details.type_url
            )));
        }
    }
    let details = load_segment_details(dataset, &field.canonical_path, &segments).await?;
    let granularity = DocumentGranularity::try_from(details.document_granularity)?;
    let field = resolve_fts_field_by_id(dataset.schema(), *field_id, granularity)?;
    let selected = dataset
        .load_scalar_index(
            IndexCriteria::default()
                .with_name(index_name)
                .for_column(&field.canonical_path)
                .supports_fts()
                .with_fts_document_granularity(granularity),
        )
        .await?;
    if selected.is_none() {
        return Err(Error::invalid_input(format!(
            "FTS index '{index_name}' is incompatible with column '{}' and {granularity:?} \
             document granularity at dataset version {}",
            field.canonical_path,
            dataset.version_id()
        )));
    }
    Ok(ResolvedFtsIndex {
        field,
        segments: segments.into(),
        details,
    })
}

/// Load the committed FTS segments selected by an optional logical index name.
///
/// `None` preserves [`load_segments`]'s first-compatible-index behavior. A supplied
/// name must identify an FTS index on `column` with the requested granularity;
/// missing or incompatible names return an error. Empty fragment coverage is
/// valid and retains the selected index's analyzer for unindexed rows.
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance_index::scalar::inverted::DocumentGranularity;
/// # async fn example(dataset: &Dataset) -> Result<()> {
/// let segments = lance::index::scalar::load_segments_with_index_name(
///     dataset, "text", DocumentGranularity::Row, Some("text_fts"),
/// ).await?;
/// assert!(segments.is_some());
/// # Ok(())
/// # }
/// ```
pub async fn load_segments_with_index_name(
    dataset: &Dataset,
    column: &str,
    document_granularity: DocumentGranularity,
    index_name: Option<&str>,
) -> Result<Option<Vec<IndexEntry>>> {
    match index_name {
        None => load_segments(dataset, column, document_granularity).await,
        Some(index_name) => {
            let selected = resolve_named_fts_index(dataset, index_name).await?;
            selected.validate_target(dataset, column, document_granularity)?;
            Ok(Some(selected.segments.to_vec()))
        }
    }
}
