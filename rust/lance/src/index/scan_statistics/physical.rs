// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::DataType;
use datafusion::scalar::ScalarValue;
use lance_index::scalar::StoredPostingStatistics;
use lance_index::scalar::bloomfilter::read_bloomfilter_scan_summary;
use lance_index::scalar::btree::read_btree_scan_summary;
use lance_index::scalar::inverted::{
    DocumentGranularity, INVERTED_INDEX_VERSION_V1, read_inverted_scan_summary,
    read_inverted_term_frequencies,
};
use lance_index::scalar::label_list::{
    LABEL_LIST_ROW_ID_DOMAIN_VERSION, read_label_list_postings, read_label_list_scan_summary,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::minhash_lsh::read_minhash_scan_summary;
use lance_index::scalar::ngram::{read_ngram_postings, read_ngram_scan_summary, scan_ngram_token};
use lance_index::scalar::zonemap::{ZoneMapIndex, ZoneMapIndexVersion};
use lance_table::format::IndexDetailsType;

use super::*;
use crate::dataset::index::LanceIndexStoreExt;

/// Unit for exact counts of stored entries. Entries can refer to deleted or stale rows.
///
/// See [Dataset::index_scan_statistics].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexScanEntryUnit {
    /// One row in a BTree leaf.
    BTreeRow,
    /// One stored membership in a value or null bitmap.
    BitmapRowMembership,
    /// One document record, including each element document of a list index.
    FtsDocument,
    /// One stored non-null label and row pair.
    LabelListMembership,
    /// One stored trigram and row pair.
    NGramPosting,
    /// One stored RTree leaf item.
    RTreeItem,
    /// One stored MinHash signature record.
    MinHashSignature,
}

/// Exact count of stored entries in a single unit.
///
/// See [Dataset::index_scan_statistics].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndexScanEntryCount {
    /// Number of stored entries.
    pub count: u64,
    /// Meaning of one stored entry.
    pub unit: IndexScanEntryUnit,
}

/// Recorded structure of a native scalar index segment.
///
/// Fields are absent when they do not apply or the supported reader cannot
/// measure them. See [Dataset::index_scan_statistics].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct IndexScanScalarStatistics {
    /// Number of BTree lookup pages or RTree logical pages.
    pub num_pages: Option<u64>,
    /// Lower bound from the BTree lookup or ZoneMap summaries.
    pub min: Option<ScalarValue>,
    /// Upper bound from the BTree lookup or ZoneMap summaries.
    pub max: Option<ScalarValue>,
    /// Number of stored bitmaps, including the null bitmap when present.
    pub num_bitmaps: Option<u64>,
    /// Number of Bloom filter blocks.
    pub num_blocks: Option<u64>,
    /// Recorded Bloom filter sizing parameter.
    pub expected_items_per_block: Option<u64>,
    /// Recorded Bloom filter false-positive target.
    pub target_false_positive_probability: Option<f64>,
    /// Number of ZoneMap summaries.
    pub zone_count: Option<u64>,
    /// Number of nulls recorded in the ZoneMap summaries.
    pub null_count: Option<u64>,
    /// Number of NaNs recorded in the ZoneMap summaries.
    pub nan_count: Option<u64>,
    /// Number of distinct indexed values, when measured.
    pub distinct_value_count: Option<u64>,
    /// Number of non-null label dictionary keys.
    pub num_labels: Option<u64>,
    /// Whether a stored posting for null list elements exists.
    pub has_null_element_bitmap: Option<bool>,
    /// Whether the file records a separate null-list bitmap.
    pub has_null_list_bitmap: Option<bool>,
    /// Number of stored trigrams, excluding the reserved null token.
    pub num_ngrams: Option<u64>,
    /// Number of stored RTree leaf items.
    pub num_items: Option<u64>,
    /// Maximum entries per logical RTree page.
    pub page_size: Option<u64>,
    /// Lower bound of the RTree in [x, y] order.
    pub bbox_min: Option<[f64; 2]>,
    /// Upper bound of the RTree in [x, y] order.
    pub bbox_max: Option<[f64; 2]>,
    /// Hash count used to build MinHash signatures.
    pub num_hashes: Option<u64>,
    /// Number of MinHash LSH bands.
    pub num_bands: Option<u64>,
    /// Token shingle size used to build MinHash signatures.
    pub shingle_size: Option<u64>,
    /// Number of stored MinHash signatures.
    pub num_signatures: Option<u64>,
}

/// Stored posting measurements for a native LabelList key.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexLabelStatistics {
    /// The caller's typed, non-null label.
    pub label: ScalarValue,
    /// Stored row memberships across contributors, if known.
    pub row_count: Option<u64>,
    /// Original serialized bitmap value bytes, if known.
    pub serialized_bitmap_bytes: Option<u64>,
}

/// Stored posting measurements for a native NGram key.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexNGramStatistics {
    /// The caller's canonical trigram.
    pub ngram: String,
    /// Stored row memberships across contributors, if known.
    pub document_frequency: Option<u64>,
    /// Original serialized posting value bytes, if known.
    pub serialized_posting_bytes: Option<u64>,
}

/// Stored corpus statistics for a native FTS segment.
///
/// Counts include entries pending index maintenance. List-element indices can
/// store multiple documents per dataset row. See [Dataset::index_scan_statistics].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexScanFtsStatistics {
    /// Stored document granularity, when established.
    pub document_granularity: Option<DocumentGranularity>,
    /// Number of stored document records, if known.
    pub num_documents: Option<u64>,
    /// Number of distinct dictionary tokens across partitions, if measured.
    pub vocab_size: Option<u64>,
    /// Number of stored document–token pairs, if available from metadata.
    pub total_postings: Option<u64>,
    /// Mean token occurrences per stored document. Absent for an empty corpus
    /// or when a partition's token count is unknown.
    pub avg_document_length: Option<f64>,
}

/// Physical posting statistics for one exact FTS dictionary token.
///
/// See [Dataset::index_term_statistics].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexTermStatistics {
    /// The caller's exact dictionary token.
    pub term: String,
    /// Number of stored documents containing the token, if all contributors are known.
    pub document_frequency: Option<u64>,
    /// Exact encoded posting bytes when attributable to the token.
    pub posting_bytes: Option<u64>,
}

fn family(segment: &IndexMetadata) -> Option<IndexDetailsType> {
    IndexDetailsType::from_url(&segment.index_details.as_ref()?.type_url)
}

fn entry_unit(
    family: IndexDetailsType,
    options: IndexScanStatisticsOptions,
) -> Option<IndexScanEntryUnit> {
    match family {
        IndexDetailsType::BTree if options.include_scalar_stats => {
            Some(IndexScanEntryUnit::BTreeRow)
        }
        IndexDetailsType::Bitmap if options.include_scalar_stats => {
            Some(IndexScanEntryUnit::BitmapRowMembership)
        }
        IndexDetailsType::Inverted if options.include_fts_stats => {
            Some(IndexScanEntryUnit::FtsDocument)
        }
        IndexDetailsType::LabelList if options.include_scalar_stats => {
            Some(IndexScanEntryUnit::LabelListMembership)
        }
        IndexDetailsType::NGram if options.include_scalar_stats => {
            Some(IndexScanEntryUnit::NGramPosting)
        }
        IndexDetailsType::RTree if options.include_scalar_stats && cfg!(feature = "geo") => {
            Some(IndexScanEntryUnit::RTreeItem)
        }
        IndexDetailsType::MinHashLsh if options.include_scalar_stats => {
            Some(IndexScanEntryUnit::MinHashSignature)
        }
        _ => None,
    }
}

fn supports_native_fts(segment: &IndexMetadata) -> bool {
    family(segment) == Some(IndexDetailsType::Inverted)
        && segment.index_version >= INVERTED_INDEX_VERSION_V1 as i32
        && index_is_usable(segment)
}

pub(super) async fn collect_physical_statistics(
    dataset: &Dataset,
    registered: &[&IndexMetadata],
    options: IndexScanStatisticsOptions,
    stats: &mut IndexScanStatistics,
    context: &str,
) -> Result<()> {
    for (&metadata, segment) in registered.iter().zip(&mut stats.segments) {
        let Some(family) = family(metadata) else {
            continue;
        };
        let segment_context = format!("{context}, segment {}", metadata.uuid);
        let scalar = if options.include_scalar_stats {
            scalar_reader(dataset, metadata, family)
                .map_err(|error| Error::index(format!("{segment_context}: {error}")))?
        } else {
            None
        };
        let unit = scalar
            .as_ref()
            .and_then(|reader| entry_unit(reader.family, options))
            .or_else(|| {
                (family == IndexDetailsType::Inverted && supports_native_fts(metadata))
                    .then(|| entry_unit(family, options))
                    .flatten()
            });
        if is_definition_only_segment(metadata) {
            segment.index_entry_count = unit.map(|unit| IndexScanEntryCount { count: 0, unit });
            continue;
        }
        let count = if let Some(reader) = scalar {
            let file = reader.file();
            inspect_scalar(dataset, metadata, reader, segment)
                .await
                .map_err(|error| Error::index(format!("{segment_context}, {file}: {error}")))?
        } else {
            None
        };
        let count = if options.include_fts_stats && supports_native_fts(metadata) {
            let measured = async {
                let store = LanceIndexStore::from_dataset_for_existing(dataset, metadata).await?;
                read_inverted_scan_summary(&store).await
            }
            .await
            .map_err(|error| {
                Error::index(format!("{segment_context}, {METADATA_FILE}: {error}"))
            })?;
            segment.fts = Some(IndexScanFtsStatistics {
                document_granularity: measured.document_granularity.or_else(|| {
                    let details = InvertedIndexDetails::decode(
                        metadata.index_details.as_ref()?.value.as_slice(),
                    )
                    .ok()?;
                    details.document_granularity.try_into().ok()
                }),
                num_documents: Some(measured.num_documents),
                vocab_size: measured.vocab_size,
                total_postings: measured.total_postings,
                avg_document_length: measured.avg_document_length,
            });
            Some(measured.num_documents)
        } else {
            count
        };
        segment.index_entry_count = count
            .zip(unit)
            .map(|(count, unit)| IndexScanEntryCount { count, unit });
    }
    let unit = common_value(stats.segments.iter().map(|segment| {
        segment
            .index_entry_count
            .as_ref()
            .map(|entries| &entries.unit)
    }))
    .copied();
    if let Some(unit) = unit {
        let count = checked_sum(
            stats
                .segments
                .iter()
                .map(|segment| segment.index_entry_count.map(|entries| entries.count)),
            context,
            "stored index entries",
        )?;
        stats.index_entry_count = count.map(|count| IndexScanEntryCount { count, unit });
    }
    Ok(())
}

struct ScalarReader {
    family: IndexDetailsType,
    version: u32,
    details: prost_types::Any,
    value_type: DataType,
}

impl ScalarReader {
    fn file(&self) -> &'static str {
        match self.family {
            IndexDetailsType::BTree => BTREE_LOOKUP_NAME,
            IndexDetailsType::Bitmap | IndexDetailsType::LabelList => BITMAP_LOOKUP_NAME,
            IndexDetailsType::BloomFilter => BLOOMFILTER_FILENAME,
            IndexDetailsType::ZoneMap => ZONEMAP_INDEX_FILENAME,
            IndexDetailsType::NGram => POSTINGS_FILENAME,
            IndexDetailsType::RTree => "page_data.lance",
            IndexDetailsType::MinHashLsh => "signatures.lance and bands.lance",
            _ => unreachable!("unsupported physical scalar reader"),
        }
    }
}

fn scalar_reader(
    dataset: &Dataset,
    metadata: &IndexMetadata,
    mut family: IndexDetailsType,
) -> Result<Option<ScalarReader>> {
    if !index_is_usable(metadata) || metadata.index_version < 0 {
        return Ok(None);
    }
    let Some(field) = metadata
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
    else {
        return Ok(None);
    };
    let Some(details) = metadata.index_details.as_deref() else {
        return Ok(None);
    };
    let mut details = details.clone();
    let mut value_type = field.data_type();
    let mut version = metadata.index_version as u32;
    if family == IndexDetailsType::Json {
        let wrapper = JsonIndexDetails::decode(details.value.as_slice())?;
        let (Some(target_version), Some(target_type)) = (
            wrapper.target_index_version,
            wrapper.recorded_target_data_type(),
        ) else {
            return Ok(None);
        };
        let Some((target, plugin)) = wrapper.resolve_target(&SCALAR_INDEX_PLUGIN_REGISTRY)? else {
            return Ok(None);
        };
        let Some(target_family) = IndexDetailsType::from_url(&target.type_url) else {
            return Ok(None);
        };
        if !matches!(
            target_family,
            IndexDetailsType::BTree
                | IndexDetailsType::Bitmap
                | IndexDetailsType::BloomFilter
                | IndexDetailsType::ZoneMap
                | IndexDetailsType::NGram
        ) || (target_family == IndexDetailsType::NGram && target_type != DataType::Utf8)
            || !wrapper.target_allows_query(&metadata.name, target, plugin)
            || wrapper
                .recorded_domain(target, &SCALAR_INDEX_PLUGIN_REGISTRY, version)
                .is_none()
        {
            return Ok(None);
        }
        family = target_family;
        version = target_version;
        value_type = target_type;
        details = target.clone();
    }
    if !matches!(
        family,
        IndexDetailsType::BTree
            | IndexDetailsType::Bitmap
            | IndexDetailsType::BloomFilter
            | IndexDetailsType::ZoneMap
            | IndexDetailsType::LabelList
            | IndexDetailsType::NGram
            | IndexDetailsType::RTree
            | IndexDetailsType::MinHashLsh
    ) || (family == IndexDetailsType::RTree && !cfg!(feature = "geo"))
    {
        return Ok(None);
    }
    if family == IndexDetailsType::LabelList {
        if version < LABEL_LIST_ROW_ID_DOMAIN_VERSION {
            return Ok(None);
        }
        let (DataType::List(item) | DataType::LargeList(item)) = value_type else {
            return Ok(None);
        };
        value_type = item.data_type().clone();
    }
    if family == IndexDetailsType::NGram
        && !matches!(value_type, DataType::Utf8 | DataType::LargeUtf8)
    {
        return Ok(None);
    }
    Ok(Some(ScalarReader {
        family,
        version,
        details,
        value_type,
    }))
}

async fn inspect_scalar(
    dataset: &Dataset,
    metadata: &IndexMetadata,
    reader: ScalarReader,
    segment: &mut IndexScanSegmentStatistics,
) -> Result<Option<u64>> {
    let ScalarReader {
        family,
        version,
        details,
        value_type,
    } = reader;
    let store = LanceIndexStore::from_dataset_for_existing(dataset, metadata).await?;
    let mut stats = IndexScanScalarStatistics::default();
    let mut count = None;
    match family {
        IndexDetailsType::BTree => {
            let Some(summary) = read_btree_scan_summary(&store, version, &value_type).await? else {
                return Ok(None);
            };
            stats.num_pages = Some(summary.num_pages);
            stats.min = summary.min;
            stats.max = summary.max;
            count = summary.stored_rows;
        }
        IndexDetailsType::Bitmap => {
            let wrapped = IndexDetails(Arc::new(details));
            let plugin = wrapped.get_plugin()?;
            let Some(summary) = plugin.load_statistics(Arc::new(store), &wrapped.0).await? else {
                return Ok(None);
            };
            stats.num_bitmaps = Some(
                summary
                    .get("num_bitmaps")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            BITMAP_LOOKUP_NAME,
                            "invalid bitmap num_bitmaps statistic",
                        )
                    })?,
            );
        }
        IndexDetailsType::BloomFilter => {
            let summary = read_bloomfilter_scan_summary(&store).await?;
            stats.num_blocks = Some(summary.num_blocks);
            stats.expected_items_per_block = summary.expected_items_per_block;
            stats.target_false_positive_probability = summary.target_false_positive_probability;
        }
        IndexDetailsType::ZoneMap => {
            let version = ZoneMapIndexVersion::from_metadata(version)?;
            let Some(summary) =
                ZoneMapIndex::read_scan_summary(&store, version, &value_type).await?
            else {
                return Ok(None);
            };
            stats.zone_count = Some(summary.zone_count);
            stats.null_count = Some(summary.null_count);
            stats.nan_count = Some(summary.nan_count);
            if let Some((min, max)) = summary.bounds {
                stats.min = Some(min);
                stats.max = Some(max);
            }
        }
        IndexDetailsType::LabelList => {
            let summary = read_label_list_scan_summary(&store, &value_type).await?;
            stats.num_labels = Some(summary.num_labels);
            stats.has_null_element_bitmap = Some(summary.has_null_element_bitmap);
            stats.has_null_list_bitmap = Some(summary.has_null_list_bitmap);
            count = (summary.num_labels == 0).then_some(0);
        }
        IndexDetailsType::NGram => {
            let num_ngrams = read_ngram_scan_summary(&store).await?;
            stats.num_ngrams = Some(num_ngrams);
            count = (num_ngrams == 0).then_some(0);
        }
        #[cfg(feature = "geo")]
        IndexDetailsType::RTree => {
            let summary = lance_geo::rtree::read_rtree_scan_summary(&store).await?;
            stats.num_items = summary.num_items;
            stats.num_pages = summary.num_pages;
            stats.page_size = summary.page_size;
            if let Some((min, max)) = summary.bounds {
                stats.bbox_min = Some(min);
                stats.bbox_max = Some(max);
            }
            count = summary.num_items;
        }
        IndexDetailsType::MinHashLsh => {
            let Some(summary) = read_minhash_scan_summary(&store, &details).await? else {
                return Ok(None);
            };
            stats.num_hashes = Some(summary.num_hashes);
            stats.num_bands = Some(summary.num_bands);
            stats.shingle_size = Some(summary.shingle_size);
            stats.num_signatures = Some(summary.num_signatures);
            count = Some(summary.num_signatures);
        }
        _ => return Ok(None),
    }
    segment.scalar = Some(stats);
    Ok(count)
}

impl Dataset {
    /// Look up exact, already normalized tokens for a named native FTS index.
    ///
    /// Frequencies count stored documents across all physical segments and
    /// partitions, including entries pending maintenance. The result follows
    /// input order. Repeated terms share their lookups. A token absent from
    /// every contributing dictionary has zero frequency. An unsupported
    /// contributor yields an unknown frequency.
    ///
    /// Reads the pinned index section, FTS metadata, dictionaries, and matching
    /// posting length rows. The current reader leaves encoded posting bytes unknown.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::index::IndexTermStatistics;
    /// # async fn inspect(dataset: &Dataset) -> Result<Vec<IndexTermStatistics>> {
    /// dataset.index_term_statistics("text_idx", &["lance".to_owned()]).await
    /// # }
    /// ```
    pub async fn index_term_statistics(
        &self,
        index_name: &str,
        terms: &[String],
    ) -> Result<Vec<IndexTermStatistics>> {
        let registered = self.table_view().to_table().load_index_metadata().await?;
        let groups = group_registered_indices(&registered, &[index_name])?;
        let segments = &groups[index_name];
        let context = format!("snapshot {}, index '{index_name}'", self.manifest().version);
        if !segments
            .iter()
            .any(|segment| family(segment) == Some(IndexDetailsType::Inverted))
            && segments
                .iter()
                .any(|segment| index_type_is_known(segment) && segment.index_details.is_some())
        {
            return Err(Error::invalid_input(format!(
                "{context}: expected a native full-text index"
            )));
        }
        validate_scan_group(segments, &context)?;
        if terms.is_empty() {
            return Ok(Vec::new());
        }

        let mut positions = HashMap::with_capacity(terms.len());
        let mut unique = Vec::with_capacity(terms.len());
        for term in terms {
            positions.entry(term.as_str()).or_insert_with(|| {
                unique.push(term.as_str());
                unique.len() - 1
            });
        }
        let mut totals = vec![Some(0u64); unique.len()];
        for &segment in segments {
            if family(segment) == Some(IndexDetailsType::Inverted)
                && is_definition_only_segment(segment)
            {
                continue;
            }
            if !supports_native_fts(segment) {
                totals.fill(None);
                continue;
            }
            let segment_context = format!("{context}, segment {}", segment.uuid);
            let frequencies = async {
                recorded_configuration(segment)?;
                let store = LanceIndexStore::from_dataset_for_existing(self, segment).await?;
                read_inverted_term_frequencies(&store, &unique).await
            }
            .await
            .map_err(|error: Error| {
                Error::index(format!("{segment_context}, {METADATA_FILE}: {error}"))
            })?;
            for (total, frequency) in totals.iter_mut().zip(frequencies) {
                *total = total
                    .zip(frequency)
                    .map(|(total, frequency)| {
                        total.checked_add(frequency).ok_or_else(|| {
                            Error::index(format!("{context}: FTS document frequency overflows u64"))
                        })
                    })
                    .transpose()?;
            }
        }
        Ok(terms
            .iter()
            .map(|term| IndexTermStatistics {
                term: term.clone(),
                document_frequency: totals[positions[term.as_str()]],
                posting_bytes: None,
            })
            .collect())
    }

    /// Return up to `limit` normalized terms ranked by stored document frequency,
    /// breaking ties by ascending term bytes. Counts sum all physical contributors,
    /// just as [Self::index_term_statistics] does; these are not live row counts.
    /// Repetition within one indexed document counts once, and list-element
    /// indices count each element as a document.
    ///
    /// Reads dictionaries and the posting-length column one partition at a time.
    /// Grouping across segments can spill to local disk. Does not read source
    /// text, document contents, positional data, or posting lists. A contributor
    /// without stored frequencies cannot produce an exact ranking.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn inspect(dataset: &Dataset) -> Result<()> {
    /// let common = dataset.index_top_terms("text_idx", 20).await?;
    /// # Ok(()) }
    /// ```
    pub async fn index_top_terms(
        &self,
        index_name: &str,
        limit: usize,
    ) -> Result<Vec<IndexTermStatistics>> {
        use arrow_array::cast::AsArray;
        use arrow_array::types::UInt64Type;
        use datafusion::functions_aggregate::expr_fn::sum;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use datafusion::prelude::col;
        use lance_datafusion::exec::{
            LanceExecutionOptions, SessionContextExt, new_session_context,
        };
        use lance_index::scalar::inverted::{
            inverted_term_frequency_schema, visit_inverted_term_frequencies,
        };
        use tokio_stream::wrappers::ReceiverStream;
        let registered = self.table_view().to_table().load_index_metadata().await?;
        let segments = keyed_segments(
            &registered,
            index_name,
            IndexDetailsType::Inverted,
            &format!("index '{index_name}'"),
        )?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let context = new_session_context(&LanceExecutionOptions {
            use_spilling: true,
            target_partition: Some(1),
            ..Default::default()
        });
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let input = RecordBatchStreamAdapter::new(
            inverted_term_frequency_schema(),
            ReceiverStream::new(rx),
        );
        let groups = context
            .read_one_shot(Box::pin(input))?
            .aggregate(
                vec![col("term")],
                vec![sum(col("document_frequency")).alias("document_frequency")],
            )?
            .sort(vec![
                col("document_frequency").sort(false, false),
                col("term").sort(true, false),
            ])?
            .limit(0, Some(limit))?;
        let producer = async {
            let mut granularity = None;
            for segment in segments {
                if family(segment) == Some(IndexDetailsType::Inverted)
                    && is_definition_only_segment(segment)
                {
                    continue;
                }
                if !supports_native_fts(segment) {
                    return Err(Error::not_supported(format!(
                        "Index '{index_name}' has a segment without readable document frequencies"
                    )));
                }
                recorded_configuration(segment)?;
                let store = LanceIndexStore::from_dataset_for_existing(self, segment).await?;
                let unit = visit_inverted_term_frequencies(
                    &store,
                    &context.runtime_env().memory_pool,
                    &tx,
                )
                .await?;
                if granularity
                    .replace(unit)
                    .is_some_and(|previous| previous != unit)
                {
                    return Err(Error::not_supported(format!(
                        "Index '{index_name}' mixes row and list-element document counts"
                    )));
                }
            }
            drop(tx);
            Ok::<_, Error>(())
        };
        let result = async {
            let mut stream = groups.execute_stream().await?;
            let mut result = Vec::new();
            while let Some(batch) = stream.try_next().await? {
                let terms = batch.column(0).as_string::<i32>();
                let counts = batch.column(1).as_primitive::<UInt64Type>();
                for index in 0..batch.num_rows() {
                    result.push(IndexTermStatistics {
                        term: terms.value(index).to_owned(),
                        document_frequency: Some(counts.value(index)),
                        posting_bytes: None,
                    });
                }
            }
            Ok::<_, Error>(result)
        };
        let (_, result) = futures::try_join!(producer, result)?;
        Ok(result)
    }
}

fn keyed_segments<'a>(
    registered: &'a [IndexMetadata],
    index_name: &str,
    expected: IndexDetailsType,
    context: &str,
) -> Result<Vec<&'a IndexMetadata>> {
    let mut groups = group_registered_indices(registered, &[index_name])?;
    let segments = groups
        .remove(index_name)
        .ok_or_else(|| Error::index_not_found(format!("name={index_name}")))?;
    validate_scan_group(&segments, context)?;
    if !segments
        .iter()
        .any(|segment| family(segment) == Some(expected))
        && segments
            .iter()
            .any(|segment| index_type_is_known(segment) && segment.index_details.is_some())
    {
        return Err(Error::invalid_input(format!(
            "{context}: expected a native {expected:?} index"
        )));
    }
    Ok(segments)
}

fn label_type(dataset: &Dataset, segment: &IndexMetadata, context: &str) -> Result<DataType> {
    let value_type = segment
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
        .map(|field| field.data_type());
    match value_type {
        Some(DataType::List(item) | DataType::LargeList(item)) => Ok(item.data_type().clone()),
        other => Err(Error::invalid_input(format!(
            "{context}: expected a List or LargeList keyed field, got {other:?}"
        ))),
    }
}

fn unique_keys<T: Clone + Eq + std::hash::Hash>(keys: &[T]) -> (Vec<T>, Vec<usize>) {
    let mut seen = HashMap::with_capacity(keys.len());
    let mut unique = Vec::new();
    let positions = keys
        .iter()
        .map(|key| {
            *seen.entry(key).or_insert_with(|| {
                unique.push(key.clone());
                unique.len() - 1
            })
        })
        .collect();
    (unique, positions)
}

enum PostingKeys<'a> {
    Labels(&'a DataType, &'a [ScalarValue]),
    NGrams(&'a [u32]),
}

impl PostingKeys<'_> {
    async fn lookup(
        self,
        dataset: &Dataset,
        segments: Vec<&IndexMetadata>,
        context: &str,
    ) -> Result<Vec<Option<StoredPostingStatistics>>> {
        let (family_expected, file, len) = match self {
            Self::Labels(_, labels) => (
                IndexDetailsType::LabelList,
                BITMAP_LOOKUP_NAME,
                labels.len(),
            ),
            Self::NGrams(tokens) => (IndexDetailsType::NGram, POSTINGS_FILENAME, tokens.len()),
        };
        let mut totals = vec![Some(StoredPostingStatistics::default()); len];
        if len == 0 {
            return Ok(totals);
        }
        for metadata in segments {
            let segment_context = format!("{context}, segment {}, {file}", metadata.uuid);
            let applicable = family(metadata) == Some(family_expected)
                && index_is_usable(metadata)
                && match self {
                    Self::Labels(..) => {
                        metadata.index_version >= LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32
                    }
                    Self::NGrams(_) => metadata.index_version >= 0,
                };
            if !applicable {
                totals.fill(None);
                continue;
            }
            if is_definition_only_segment(metadata) {
                continue;
            }
            let contributions = async {
                recorded_configuration(metadata)?;
                let store = LanceIndexStore::from_dataset_for_existing(dataset, metadata).await?;
                match self {
                    Self::Labels(label_type, labels) => {
                        read_label_list_postings(&store, label_type, labels).await
                    }
                    Self::NGrams(tokens) => read_ngram_postings(&store, tokens).await,
                }
            }
            .await
            .map_err(|error: Error| Error::index(format!("{segment_context}: {error}")))?;
            for (total, contribution) in totals.iter_mut().zip(contributions) {
                if let Some(total) = total {
                    let add = |value: u64, increment| {
                        value.checked_add(increment).ok_or_else(|| {
                            Error::index(format!(
                                "{segment_context}: stored posting totals overflow u64"
                            ))
                        })
                    };
                    total.count = add(total.count, contribution.count)?;
                    total.bytes = add(total.bytes, contribution.bytes)?;
                }
            }
        }
        Ok(totals)
    }
}

impl Dataset {
    /// Resolve the native LabelList key type for binding argument conversion.
    #[doc(hidden)]
    pub async fn index_label_statistics_key_type(&self, index_name: &str) -> Result<DataType> {
        let registered = self.table_view().to_table().load_index_metadata().await?;
        let context = format!("snapshot {}, index '{index_name}'", self.manifest().version);
        let segments = keyed_segments(
            &registered,
            index_name,
            IndexDetailsType::LabelList,
            &context,
        )?;
        label_type(self, segments[0], &context)
    }

    /// Look up typed, non-null keys in a named native LabelList index.
    ///
    /// The result follows input order. Repeated keys share I/O. Counts and
    /// serialized bitmap value lengths are measured before remapping or
    /// deletion filtering. Unknown contributors leave the measurements absent.
    /// A cold lookup can read the entire projected dictionary and the matching
    /// postings. Warm lookups can reuse the dictionary. Serialized lengths
    /// exclude file metadata and shared page overhead.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use datafusion::scalar::ScalarValue;
    /// # async fn inspect(dataset: &Dataset) -> Result<()> {
    /// let stats = dataset.index_label_statistics("tags_idx", &[ScalarValue::from("red")]).await?;
    /// # Ok(()) }
    /// ```
    pub async fn index_label_statistics(
        &self,
        index_name: &str,
        labels: &[ScalarValue],
    ) -> Result<Vec<IndexLabelStatistics>> {
        let registered = self.table_view().to_table().load_index_metadata().await?;
        let context = format!("snapshot {}, index '{index_name}'", self.manifest().version);
        let segments = keyed_segments(
            &registered,
            index_name,
            IndexDetailsType::LabelList,
            &context,
        )?;
        let label_type = label_type(self, segments[0], &context)?;
        if let Some(label) = labels
            .iter()
            .find(|label| label.is_null() || label.data_type() != label_type)
        {
            return Err(Error::invalid_input(format!(
                "{context}: expected a non-null label of type {label_type}, got {label:?}"
            )));
        }
        let (unique, positions) = unique_keys(labels);
        let totals = PostingKeys::Labels(&label_type, &unique)
            .lookup(self, segments, &context)
            .await?;
        Ok(labels
            .iter()
            .zip(positions)
            .map(|(label, position)| IndexLabelStatistics {
                label: label.clone(),
                row_count: totals[position].map(|posting| posting.count),
                serialized_bitmap_bytes: totals[position].map(|posting| posting.bytes),
            })
            .collect())
    }

    /// Look up exact native NGram dictionary keys of three ASCII lowercase
    /// letters or digits.
    ///
    /// Counts and serialized posting lengths describe stored data before
    /// remapping or deletion filtering. A cold lookup reads the projected
    /// dictionary and matching postings. Warm lookups can reuse the dictionary.
    /// Results preserve order and duplicate keys share I/O.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn inspect(dataset: &Dataset) -> Result<()> {
    /// let stats = dataset.index_ngram_statistics("text_idx", &["abc".to_owned()]).await?;
    /// # Ok(()) }
    /// ```
    pub async fn index_ngram_statistics(
        &self,
        index_name: &str,
        ngrams: &[String],
    ) -> Result<Vec<IndexNGramStatistics>> {
        let registered = self.table_view().to_table().load_index_metadata().await?;
        let context = format!("snapshot {}, index '{index_name}'", self.manifest().version);
        let segments = keyed_segments(&registered, index_name, IndexDetailsType::NGram, &context)?;
        let value_type = segments[0]
            .keyed_field()
            .and_then(|id| self.schema().field_by_id(id))
            .map(|field| field.data_type());
        if !matches!(value_type, Some(DataType::Utf8 | DataType::LargeUtf8)) {
            return Err(Error::invalid_input(format!(
                "{context}: expected a string keyed field, got {value_type:?}"
            )));
        }
        let (unique, positions) = unique_keys(ngrams);
        let tokens = unique
            .iter()
            .map(|ngram| scan_ngram_token(ngram))
            .collect::<Result<Vec<_>>>()?;
        let totals = PostingKeys::NGrams(&tokens)
            .lookup(self, segments, &context)
            .await?;
        Ok(ngrams
            .iter()
            .zip(positions)
            .map(|(ngram, position)| IndexNGramStatistics {
                ngram: ngram.clone(),
                document_frequency: totals[position].map(|posting| posting.count),
                serialized_posting_bytes: totals[position].map(|posting| posting.bytes),
            })
            .collect())
    }
}
