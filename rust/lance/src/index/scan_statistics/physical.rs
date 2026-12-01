// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion::scalar::ScalarValue;
use lance_index::scalar::bloomfilter::read_bloomfilter_scan_summary;
use lance_index::scalar::btree::read_btree_scan_summary;
use lance_index::scalar::inverted::{
    DocumentGranularity, INVERTED_INDEX_VERSION_V1, read_inverted_scan_summary,
    read_inverted_term_frequencies,
};
use lance_index::scalar::lance_format::LanceIndexStore;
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
    /// Number of BTree lookup pages.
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
        let unit = entry_unit(family, options);
        if is_definition_only_segment(metadata) {
            segment.index_entry_count = unit.map(|unit| IndexScanEntryCount { count: 0, unit });
            continue;
        }
        let segment_context = format!("{context}, segment {}", metadata.uuid);
        let count = if options.include_scalar_stats {
            inspect_scalar(dataset, metadata, family, segment)
                .await
                .map_err(|error| Error::index(format!("{segment_context}: {error}")))?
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

async fn inspect_scalar(
    dataset: &Dataset,
    metadata: &IndexMetadata,
    family: IndexDetailsType,
    segment: &mut IndexScanSegmentStatistics,
) -> Result<Option<u64>> {
    if !matches!(
        family,
        IndexDetailsType::BTree
            | IndexDetailsType::Bitmap
            | IndexDetailsType::BloomFilter
            | IndexDetailsType::ZoneMap
    ) || !index_is_usable(metadata)
        || metadata.index_version < 0
    {
        return Ok(None);
    }
    let Some(field) = metadata
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
    else {
        return Ok(None);
    };
    let store = LanceIndexStore::from_dataset_for_existing(dataset, metadata).await?;
    let mut stats = IndexScanScalarStatistics::default();
    let mut count = None;
    match family {
        IndexDetailsType::BTree => {
            let Some(summary) =
                read_btree_scan_summary(&store, metadata.index_version as u32, &field.data_type())
                    .await?
            else {
                return Ok(None);
            };
            stats.num_pages = Some(summary.num_pages);
            stats.min = summary.min;
            stats.max = summary.max;
            count = summary.stored_rows;
        }
        IndexDetailsType::Bitmap => {
            let Some(details) = &metadata.index_details else {
                return Ok(None);
            };
            let wrapped = IndexDetails(details.clone());
            let plugin = wrapped.get_plugin()?;
            let Some(summary) = plugin.load_statistics(Arc::new(store), details).await? else {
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
            let version = ZoneMapIndexVersion::from_metadata(metadata.index_version as u32)?;
            let Some(summary) =
                ZoneMapIndex::read_scan_summary(&store, version, &field.data_type()).await?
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
}
