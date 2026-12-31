// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::sync::Arc;

use lance_index::IndexCriteria;
use lance_index::scalar::InvertedIndexParams;
use lance_index::scalar::inverted::DocumentGranularity;
use lance_index::scalar::inverted::query::{CombinedFieldsQuery, FtsQuery, fill_fts_query_column};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;
use uuid::Uuid;

use super::Scanner;
use super::fts::phrase_needs_positions;
use crate::index::DatasetIndexExt;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::scalar::inverted::{
    ResolvedFtsIndex, fts_index_fragment_bitmap, load_segments, resolve_fts_field,
    resolve_named_fts_index, resolve_selected_fts_index,
};
use crate::{Error, Result};

#[derive(Debug)]
pub(super) struct FtsIndexSelection {
    name: String,
    resolved: OnceCell<ResolvedFtsIndex>,
}

impl Scanner {
    /// Select one logical FTS index for this scanner's full-text query.
    ///
    /// The name applies to either the primary FTS query or an FTS query filter.
    /// Missing fields and document granularity are inferred from that index;
    /// explicit fields and granularity must agree. Queries spanning more than
    /// one indexed field are not supported with a name. Missing or incompatible
    /// indices fail during planning, including scans that would return no rows.
    ///
    /// Empty coverage remains valid: unindexed rows use the selected analyzer.
    /// Ordinary FTS retrieval honors [`Self::fast_search`]; FTS reranking over
    /// vector candidates retains its flat execution semantics. Without a name, the first
    /// compatible index in snapshot metadata order is used, with no preference
    /// for freshness or coverage. Replacing the query retains this selection.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance_index::scalar::FullTextSearchQuery;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let mut scanner = dataset.scan();
    /// scanner.full_text_search(FullTextSearchQuery::new("hello".into()))?;
    /// scanner.with_fts_index_name("text_fts")?;
    /// let results = scanner.try_into_batch().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_fts_index_name(&mut self, index_name: impl Into<String>) -> Result<&mut Self> {
        let index_name = index_name.into();
        if index_name.is_empty() {
            return Err(Error::invalid_input("FTS index_name must not be empty"));
        }
        self.fts_index_selection = Some(Arc::new(FtsIndexSelection {
            name: index_name,
            resolved: OnceCell::new(),
        }));
        self.fts_segment_selection = Arc::new(OnceCell::new());
        Ok(self)
    }

    pub(super) fn fts_index_name(&self) -> Option<&str> {
        self.fts_index_selection
            .as_ref()
            .map(|selection| selection.name.as_str())
    }

    pub(super) fn fts_index_segments(&self) -> Option<&[Uuid]> {
        if self.full_text_query.is_some() && self.nearest.is_none() {
            self.index_segments.as_deref()
        } else {
            None
        }
    }

    pub(super) async fn named_fts_index(&self) -> Result<Option<&ResolvedFtsIndex>> {
        match &self.fts_index_selection {
            None => Ok(None),
            Some(selection) => selection
                .resolved
                .get_or_try_init(|| resolve_named_fts_index(&self.dataset, &selection.name))
                .await
                .map(Some),
        }
    }

    /// Bypass any on-disk FTS index on `column` and evaluate queries flat with
    /// `params`. Used when an SSTable's index is absent or was built with
    /// different tokenizer or position settings than the table's current index.
    pub(in crate::dataset) fn with_flat_fts_params(
        &mut self,
        column: &str,
        params: InvertedIndexParams,
    ) -> Result<&mut Self> {
        let field = resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;
        Arc::make_mut(self.flat_fts_params.get_or_insert_with(Default::default))
            .insert(field.final_field_id, params);
        Ok(self)
    }

    pub(super) fn flat_fts_params_for(&self, column: &str) -> Result<Option<&InvertedIndexParams>> {
        let Some(flat_fts_params) = &self.flat_fts_params else {
            return Ok(None);
        };
        let field = resolve_fts_field(self.dataset.schema(), column, DocumentGranularity::Row)?;
        Ok(flat_fts_params.get(&field.final_field_id))
    }

    pub(super) async fn selected_fts_index(&self) -> Result<Option<&ResolvedFtsIndex>> {
        if let Some(segment_uuids) = self.fts_index_segments() {
            return self
                .fts_segment_selection
                .get_or_try_init(|| {
                    resolve_selected_fts_index(&self.dataset, segment_uuids, self.fts_index_name())
                })
                .await
                .map(Some);
        }
        self.named_fts_index().await
    }

    pub(super) async fn fts_index_metadata(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
    ) -> Result<Option<IndexMetadata>> {
        if self.flat_fts_params_for(column)?.is_some() {
            return Ok(None);
        }
        if self.fts_index_segments().is_some() {
            let Some(index) = self.selected_fts_index().await? else {
                return Ok(None);
            };
            index.validate_target(&self.dataset, column, document_granularity)?;
            let active = self.retain_relevant_index_segments(index.segments.to_vec());
            return Ok(active.into_iter().next());
        }
        if let Some(index) = self.named_fts_index().await? {
            index.validate_target(&self.dataset, column, document_granularity)?;
            return Ok(index.segments.first().cloned());
        }
        self.dataset
            .load_scalar_index(
                IndexCriteria::default()
                    .for_column(column)
                    .supports_fts()
                    .with_fts_document_granularity(document_granularity),
            )
            .await
    }

    pub(super) async fn fts_segments(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
    ) -> Result<Option<Vec<IndexMetadata>>> {
        if self.flat_fts_params_for(column)?.is_some() {
            return Ok(None);
        }
        if self.fts_index_segments().is_some() {
            let Some(index) = self.selected_fts_index().await? else {
                return Ok(None);
            };
            index.validate_target(&self.dataset, column, document_granularity)?;
            let active = self.retain_relevant_index_segments(index.segments.to_vec());
            return Ok((!active.is_empty()).then_some(active));
        }
        if let Some(index) = self.named_fts_index().await? {
            index.validate_target(&self.dataset, column, document_granularity)?;
            return Ok(Some(index.segments.to_vec()));
        }
        load_segments(&self.dataset, column, document_granularity).await
    }

    pub(super) async fn fts_unindexed_fragments(
        &self,
        index_name: &str,
        column: &str,
        document_granularity: DocumentGranularity,
    ) -> Result<Vec<Fragment>> {
        if self.fts_index_segments().is_some() {
            let Some(target_fragments) = &self.fragments else {
                // Explicit segment selection without a fragment scope searches only
                // the selected segments; appended unindexed fragments are excluded.
                return Ok(Vec::new());
            };
            let covered = self
                .fts_fragment_bitmap(column, document_granularity)
                .await?
                .unwrap_or_default();
            return Ok(target_fragments
                .iter()
                .filter(|fragment| !covered.contains(fragment.id as u32))
                .cloned()
                .collect());
        }
        self.dataset.unindexed_fragments(index_name).await
    }

    pub(super) async fn fts_overlay_scope<'a>(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
        default_scope: &'a [Fragment],
    ) -> Result<Cow<'a, [Fragment]>> {
        if self.fts_index_segments().is_some() && self.fragments.is_none() {
            // `None` here only happens for legacy segments lacking `fragment_bitmap`,
            // in which case overlay detection must conservatively inspect `default_scope`.
            let Some(covered) = self
                .fts_fragment_bitmap(column, document_granularity)
                .await?
            else {
                return Ok(Cow::Borrowed(default_scope));
            };
            let scoped = default_scope
                .iter()
                .filter(|fragment| covered.contains(fragment.id as u32))
                .cloned()
                .collect();
            return Ok(Cow::Owned(scoped));
        }
        Ok(Cow::Borrowed(default_scope))
    }

    pub(super) async fn fts_fragment_bitmap(
        &self,
        column: &str,
        document_granularity: DocumentGranularity,
    ) -> Result<Option<RoaringBitmap>> {
        if self.flat_fts_params_for(column)?.is_some() {
            return Ok(None);
        }
        if self.fts_index_selection.is_none() && self.fts_index_segments().is_none() {
            return fts_index_fragment_bitmap(&self.dataset, column, document_granularity).await;
        }
        let Some(segments) = self.fts_segments(column, document_granularity).await? else {
            return Ok(self.fts_index_segments().map(|_| RoaringBitmap::new()));
        };
        Ok(segments
            .iter()
            .try_fold(RoaringBitmap::new(), |mut coverage, segment| {
                coverage |= segment.fragment_bitmap.as_ref()?;
                Some(coverage)
            }))
    }

    pub(super) fn bind_named_fts_query(
        &self,
        query: &mut FtsQuery,
        index: &ResolvedFtsIndex,
    ) -> Result<()> {
        *query = fill_fts_query_column(
            query,
            std::slice::from_ref(&index.field.canonical_path),
            false,
        )?;
        let standalone = matches!(query, FtsQuery::Phrase(_));
        self.bind_named_fts_leaves(query, index, standalone)
    }

    fn bind_named_fts_leaves(
        &self,
        query: &mut FtsQuery,
        index: &ResolvedFtsIndex,
        standalone: bool,
    ) -> Result<()> {
        match query {
            FtsQuery::Match(query) => {
                let column = query
                    .column
                    .as_deref()
                    .ok_or_else(|| Error::invalid_input("FTS query requires a column"))?;
                let granularity = query
                    .document_granularity
                    .unwrap_or(index.field.document_granularity);
                index.validate_target(&self.dataset, column, granularity)?;
                query.column = Some(index.field.canonical_path.clone());
                query.document_granularity = Some(granularity);
            }
            FtsQuery::Phrase(query) => {
                let column = query
                    .column
                    .as_deref()
                    .ok_or_else(|| Error::invalid_input("FTS query requires a column"))?;
                let granularity = query
                    .document_granularity
                    .unwrap_or(index.field.document_granularity);
                index.validate_target(&self.dataset, column, granularity)?;
                if !index.details.with_position && !(standalone && query.allow_text_fallback) {
                    return Err(phrase_needs_positions(&index.segments[0].name, standalone));
                }
                query.column = Some(index.field.canonical_path.clone());
                query.document_granularity = Some(granularity);
            }
            FtsQuery::Boolean(query) => {
                for child in query
                    .must
                    .iter_mut()
                    .chain(&mut query.should)
                    .chain(&mut query.must_not)
                {
                    self.bind_named_fts_leaves(child, index, false)?;
                }
            }
            FtsQuery::Boost(query) => {
                self.bind_named_fts_leaves(&mut query.positive, index, false)?;
                self.bind_named_fts_leaves(&mut query.negative, index, false)?;
            }
            FtsQuery::MultiMatch(query) => {
                for child in &mut query.match_queries {
                    let column = child
                        .column
                        .as_deref()
                        .ok_or_else(|| Error::invalid_input("FTS query requires a column"))?;
                    let granularity = child
                        .document_granularity
                        .unwrap_or(index.field.document_granularity);
                    index.validate_target(&self.dataset, column, granularity)?;
                    child.column = Some(index.field.canonical_path.clone());
                    child.document_granularity = Some(granularity);
                }
            }
            FtsQuery::CombinedFields(query) => {
                if self.fts_index_segments().is_some() {
                    return Err(Error::not_supported(
                        "with_index_segments is not supported for combined_fields queries"
                            .to_string(),
                    ));
                }
                if query.column_names().len() != 1 {
                    return Err(Error::invalid_input(format!(
                        "FTS index '{}' requires one field, but combined_fields targets {} fields",
                        index.segments[0].name,
                        query.column_names().len()
                    )));
                }
                for column in query.column_names() {
                    index.validate_target(&self.dataset, column, DocumentGranularity::Row)?;
                }
                *query = CombinedFieldsQuery::try_new(
                    query.terms().to_owned(),
                    vec![index.field.canonical_path.clone()],
                )?
                .try_with_boosts(query.weighted_columns().map(|(_, weight)| weight).collect())?
                .try_with_boost(query.boost())?
                .with_operator(query.operator());
            }
        }
        Ok(())
    }
}
