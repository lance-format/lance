// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;

use lance_index::IndexCriteria;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::{
    DocumentGranularity, InvertedIndexParams, is_inverted_details_type,
};
use lance_table::format::IndexMetadata;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use uuid::Uuid;

use super::{
    ResolvedFtsField, load_segment_details, load_segments, resolve_fts_field,
    resolve_fts_field_by_id,
};
use crate::index::DatasetIndexExt;
use crate::index::field_dependencies::input_field_ids;
use crate::index::loading::load_all_indices;
use crate::index::scalar::{fetch_index_details, index_matches_criteria};
use crate::index::segment::{index_is_usable, segment_has_inverted_details};
use crate::{Dataset, Error, Result};

/// The logical index remains bound even when execution searches no indexed segments.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedFtsIndex {
    pub field: ResolvedFtsField,
    pub segments: Arc<[IndexMetadata]>,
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
                self.segments[0].name,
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
        if let Some(details) = &segment.index_details
            && !is_inverted_details_type(&details.type_url)
        {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.uuid, details.type_url
            )));
        }
        if !segment.declares_same_fields(first) {
            return Err(Error::invalid_input(format!(
                "FTS index '{index_name}' has inconsistent fields across segments {} and {}",
                first.uuid, segment.uuid
            )));
        }
    }
    let inputs = input_field_ids(first)?;
    let [field_id] = inputs.as_ref() else {
        return Err(Error::invalid_input(format!(
            "FTS index '{index_name}' must have one input field, got {inputs:?}"
        )));
    };
    let field = resolve_fts_field_by_id(dataset.schema(), *field_id, DocumentGranularity::Row)?;
    for segment in &segments {
        let details = fetch_index_details(dataset, &field.canonical_path, segment).await?;
        if !is_inverted_details_type(&details.type_url) {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.uuid, details.type_url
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

pub(crate) async fn resolve_selected_fts_index(
    dataset: &Dataset,
    segment_uuids: &[Uuid],
    expected_index_name: Option<&str>,
) -> Result<ResolvedFtsIndex> {
    if segment_uuids.is_empty() {
        return Err(Error::invalid_input(
            "with_index_segments does not accept an empty segment list".to_string(),
        ));
    }
    let requested_set = segment_uuids.iter().copied().collect::<HashSet<_>>();
    let all_indices = dataset.load_indices().await?;
    let mut segments = all_indices
        .iter()
        .filter(|idx| requested_set.contains(&idx.uuid))
        .cloned()
        .collect::<Vec<_>>();
    if segments.len() != requested_set.len() {
        let found_set = segments.iter().map(|idx| idx.uuid).collect::<HashSet<_>>();
        let mut missing_segments = requested_set
            .difference(&found_set)
            .map(ToString::to_string)
            .collect::<Vec<_>>();
        missing_segments.sort_unstable();
        return Err(Error::invalid_input(format!(
            "with_index_segments referenced unknown index segments: {missing_segments:?}"
        )));
    }
    let index_name = segments[0].name.clone();
    if segments.iter().any(|segment| segment.name != index_name) {
        return Err(Error::invalid_input(
            "with_index_segments must reference segments from a single logical index".to_string(),
        ));
    }
    if let Some(expected) = expected_index_name
        && expected != index_name
    {
        return Err(Error::invalid_input(format!(
            "with_index_segments selected FTS index '{index_name}', which does not match requested FTS index '{expected}'"
        )));
    }
    let first = &segments[0];
    for segment in &segments {
        if let Some(details) = &segment.index_details
            && !is_inverted_details_type(&details.type_url)
        {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.uuid, details.type_url
            )));
        }
        if !segment.declares_same_fields(first) {
            return Err(Error::invalid_input(format!(
                "FTS index '{index_name}' has inconsistent fields across segments {} and {}",
                first.uuid, segment.uuid
            )));
        }
    }
    let field_id = {
        let inputs = input_field_ids(first)?;
        let [field_id] = inputs.as_ref() else {
            return Err(Error::invalid_input(format!(
                "FTS index '{index_name}' must have one input field, got {inputs:?}"
            )));
        };
        *field_id
    };
    let field = resolve_fts_field_by_id(dataset.schema(), field_id, DocumentGranularity::Row)?;
    for segment in &segments {
        let details = fetch_index_details(dataset, &field.canonical_path, segment).await?;
        if !is_inverted_details_type(&details.type_url) {
            return Err(Error::invalid_input(format!(
                "Index '{index_name}' segment {} is not an FTS index (details type {})",
                segment.uuid, details.type_url
            )));
        }
    }
    // Strip withdrawn fragment coverage on stable-row-ID datasets just like `load_indices_by_name`.
    dataset.verify_fts_coverage(&mut segments).await?;
    let details = load_segment_details(dataset, &field.canonical_path, &segments).await?;
    let granularity = DocumentGranularity::try_from(details.document_granularity)?;
    let field = resolve_fts_field_by_id(dataset.schema(), field_id, granularity)?;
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
) -> Result<Option<Vec<IndexMetadata>>> {
    match index_name {
        None => load_segments(dataset, column, document_granularity).await,
        Some(index_name) => {
            let selected = resolve_named_fts_index(dataset, index_name).await?;
            selected.validate_target(dataset, column, document_granularity)?;
            Ok(Some(selected.segments.to_vec()))
        }
    }
}

/// Select withdrawn definitions for FTS discovery and analyzer lookup.
///
/// Only supported inverted definitions in tagged histories provide this
/// configuration fallback. Their postings remain excluded from query planning.
pub(crate) fn withdrawn_fts_definitions(
    stored: &[IndexMetadata],
) -> impl Iterator<Item = &IndexMetadata> {
    let has_tagged_history = stored
        .iter()
        .any(|index| index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 1);
    stored.iter().filter(move |index| {
        has_tagged_history
            && index_is_usable(index)
            && segment_has_inverted_details(index)
            && index
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.is_empty())
    })
}

/// Read the selected analyzer without making withdrawn postings queryable.
/// Tagged column replacement withdraws coverage but preserves the analyzer
/// contract for flat searches over the replacement values.
pub(crate) async fn load_fts_tokenizer_params(
    dataset: &Dataset,
    column: &str,
    document_granularity: DocumentGranularity,
    index_name: Option<&str>,
) -> Result<Option<InvertedIndexParams>> {
    if let Some(segments) =
        load_segments_with_index_name(dataset, column, document_granularity, index_name).await?
    {
        let segment = segments
            .first()
            .ok_or_else(|| Error::internal("FTS tokenizer metadata has no segment"))?;
        return super::load_segment_params(dataset, segment).await.map(Some);
    }

    let stored = load_all_indices(dataset).await?;
    let criteria = IndexCriteria::default()
        .for_column(column)
        .supports_fts()
        .with_fts_document_granularity(document_granularity);
    for index in withdrawn_fts_definitions(&stored) {
        let Some(field) = index
            .keyed_field()
            .and_then(|id| dataset.schema().field_by_id(id))
        else {
            continue;
        };
        if index_matches_criteria(index, &criteria, &[field], true, dataset.schema())? {
            return super::load_segment_params(dataset, index).await.map(Some);
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_index::pbold::BTreeIndexDetails;
    use lance_index::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION;
    use roaring::RoaringBitmap;
    use uuid::Uuid;

    #[rstest::rstest]
    #[case::without_history(None, &[])]
    #[case::untagged_history(Some(0), &[])]
    #[case::tagged_history(Some(1), &["withdrawn_fts", "other_withdrawn_fts"])]
    #[case::unsupported_history(Some(2), &[])]
    fn withdrawn_fts_definitions_require_supported_tagged_history(
        #[case] history_version: Option<i32>,
        #[case] expected: &[&str],
    ) {
        let inverted = IndexMetadata {
            uuid: Uuid::nil(),
            fields: vec![0],
            covering_fields: vec![],
            name: "withdrawn_fts".into(),
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::new()),
            index_details: Some(Arc::new(
                prost_types::Any::from_msg(&InvertedIndexDetails::default()).unwrap(),
            )),
            index_version: INVERTED_ROW_ADDR_DOMAIN_VERSION as i32,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let mut stored = vec![
            inverted.clone(),
            IndexMetadata {
                name: "covered_fts".into(),
                fragment_bitmap: Some([5].into_iter().collect()),
                ..inverted.clone()
            },
            IndexMetadata {
                name: "unknown_coverage_fts".into(),
                fragment_bitmap: None,
                ..inverted.clone()
            },
            IndexMetadata {
                name: "unsupported_version_fts".into(),
                index_version: i32::MAX,
                ..inverted.clone()
            },
            IndexMetadata {
                name: "unsupported_field_fts".into(),
                fields: vec![-1],
                ..inverted.clone()
            },
            IndexMetadata {
                name: "unknown_type".into(),
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "/example.UnknownIndexDetails".into(),
                    value: vec![],
                })),
                ..inverted.clone()
            },
            IndexMetadata {
                name: "missing_details".into(),
                index_details: None,
                ..inverted.clone()
            },
            IndexMetadata {
                name: "btree".into(),
                index_details: Some(Arc::new(
                    prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap(),
                )),
                index_version: 0,
                ..inverted.clone()
            },
        ];
        if let Some(index_version) = history_version {
            stored.push(IndexMetadata {
                name: FRAG_REUSE_INDEX_NAME.into(),
                fields: vec![],
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "/lance.table.FragmentReuseIndexDetails".into(),
                    value: vec![],
                })),
                index_version,
                ..inverted.clone()
            });
        }
        stored.push(IndexMetadata {
            name: "other_withdrawn_fts".into(),
            fields: vec![1],
            ..inverted
        });

        let selected = withdrawn_fts_definitions(&stored)
            .map(|index| index.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(selected, expected);
    }
}
