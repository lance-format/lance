// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::super::documents::TOTAL_TOKENS_KEY;
use super::*;

/// Stored corpus measurements before applying dataset visibility or index maintenance.
#[derive(Debug)]
#[non_exhaustive]
pub struct InvertedScanSummary {
    pub document_granularity: Option<DocumentGranularity>,
    pub num_documents: u64,
    pub vocab_size: Option<u64>,
    pub total_postings: Option<u64>,
    pub avg_document_length: Option<f64>,
}

struct ScanMetadata {
    partitions: Vec<u64>,
    token_format: TokenSetFormat,
}

async fn read_scan_metadata(store: &dyn IndexStore) -> Result<ScanMetadata> {
    let reader = store.open_index_file(METADATA_FILE).await?;
    let metadata = &reader.schema().metadata;
    let required = |key| {
        metadata.get(key).ok_or_else(|| {
            Error::corrupt_file_named(METADATA_FILE, format!("missing FTS {key} metadata"))
        })
    };
    let _: InvertedIndexParams = serde_json::from_str(required("params")?)?;
    let partitions: Vec<u64> = serde_json::from_str(required("partitions")?)?;
    let token_format = metadata
        .get(TOKEN_SET_FORMAT_KEY)
        .map(|name| TokenSetFormat::from_str(name))
        .transpose()?
        .unwrap_or(TokenSetFormat::Arrow);
    parse_format_version_from_metadata(metadata)?;
    let mut ids = HashSet::with_capacity(partitions.len());
    if !partitions.iter().all(|id| ids.insert(*id)) {
        return Err(Error::corrupt_file_named(
            METADATA_FILE,
            "duplicate FTS partition IDs",
        ));
    }
    Ok(ScanMetadata {
        partitions,
        token_format,
    })
}

/// Read a partitioned native inverted index's document footers, sorted
/// dictionaries, and posting length columns. Counts include stale entries.
pub async fn read_inverted_scan_summary(store: &dyn IndexStore) -> Result<InvertedScanSummary> {
    let metadata = read_scan_metadata(store).await?;
    let partition_count = metadata.partitions.len();
    let partitions = stream::iter(metadata.partitions.into_iter().map(|id| async move {
        let docs_path = doc_file_path(id);
        let docs = store.open_index_file(&docs_path).await?;
        let document_count = docs.num_rows() as u64;
        if document_count > u64::from(u32::MAX) {
            return Err(Error::corrupt_file_named(
                &docs_path,
                "FTS document count exceeds DocId capacity",
            ));
        }
        let total_tokens = docs
            .schema()
            .metadata
            .get(TOTAL_TOKENS_KEY)
            .map(|value| {
                value.parse::<u64>().map_err(|error| {
                    Error::corrupt_file_named(
                        &docs_path,
                        format!("invalid {TOTAL_TOKENS_KEY}: {error}"),
                    )
                })
            })
            .transpose()?
            .or((document_count == 0).then_some(0));
        let rank = document_coordinate_rank(&arrow_schema::Schema::from(docs.schema()));
        let tokens = TokenSet::load(
            store.open_index_file(&token_file_path(id)).await?,
            metadata.token_format,
        )
        .await?;
        let posting = store.open_index_file(&posting_file_path(id)).await?;
        let total_postings = if supports_stored_posting_lengths(posting.as_ref()) {
            if tokens.len() != posting.num_rows() {
                return Err(Error::corrupt_file_named(
                    &posting_file_path(id),
                    "FTS dictionary and posting counts differ",
                ));
            }
            let mut total = 0u64;
            let mut batches = posting
                .clone()
                .read_range_stream(0..posting.num_rows(), Some(&[LENGTH_COL]), 4096, 1)
                .await?;
            while let Some(batch) = batches.try_next().await? {
                for &length in stored_posting_lengths(&batch)?.values() {
                    total = add_count(total, u64::from(length), "postings")?;
                }
            }
            Some(total)
        } else {
            None
        };
        Ok((document_count, total_tokens, rank, tokens, total_postings))
    }))
    .buffer_unordered(store.io_parallelism().max(1));
    futures::pin_mut!(partitions);
    let mut dictionaries = Vec::with_capacity(partition_count);
    let mut num_documents = 0u64;
    let mut total_tokens = Some(0u64);
    let mut total_postings = Some(0u64);
    let mut rank = None;
    while let Some((docs, tokens, partition_rank, dictionary, postings)) =
        partitions.try_next().await?
    {
        if rank.is_some_and(|rank| rank != partition_rank) {
            return Err(Error::index(
                "FTS partitions have inconsistent document coordinate ranks",
            ));
        }
        rank = Some(partition_rank);
        num_documents = add_count(num_documents, docs, "documents")?;
        total_tokens = add_optional_count(total_tokens, tokens, "tokens")?;
        total_postings = add_optional_count(total_postings, postings, "postings")?;
        dictionaries.push(dictionary);
    }

    // Both supported on-disk dictionary formats are loaded as sorted FST maps.
    // The union keeps one cursor per partition and never builds a vocabulary map.
    let mut union = fst::map::OpBuilder::new();
    for dictionary in &dictionaries {
        let TokenMap::Fst(map) = dictionary.token_map() else {
            return Err(Error::index(
                "FTS scan summary expected a sorted dictionary",
            ));
        };
        union.push(map);
    }
    let mut union = union.union();
    let mut vocab_size = 0u64;
    while union.next().is_some() {
        vocab_size = add_count(vocab_size, 1, "vocabulary")?;
    }
    Ok(InvertedScanSummary {
        document_granularity: rank.map(|rank| {
            if rank == 0 {
                DocumentGranularity::Row
            } else {
                DocumentGranularity::ListElement
            }
        }),
        num_documents,
        vocab_size: Some(vocab_size),
        total_postings,
        avg_document_length: total_tokens
            .filter(|_| num_documents != 0)
            .map(|tokens| tokens as f64 / num_documents as f64),
    })
}

/// Look up exact dictionary tokens in a partitioned native inverted index.
/// Only matching posting length rows are read, and document files are skipped.
pub async fn read_inverted_term_frequencies(
    store: &dyn IndexStore,
    terms: &[&str],
) -> Result<Vec<Option<u64>>> {
    let metadata = read_scan_metadata(store).await?;
    let partitions = stream::iter(metadata.partitions.into_iter().map(|id| async move {
        let tokens = TokenSet::load(
            store.open_index_file(&token_file_path(id)).await?,
            metadata.token_format,
        )
        .await?;
        let token_ids: Vec<_> = terms.iter().map(|term| tokens.get(term)).collect();
        let mut frequencies = vec![Some(0); terms.len()];
        if token_ids.iter().all(Option::is_none) {
            return Ok::<_, Error>(frequencies);
        }
        let path = posting_file_path(id);
        let posting = store.open_index_file(&path).await?;
        let has_lengths = supports_stored_posting_lengths(posting.as_ref());
        if !has_lengths {
            for (frequency, id) in frequencies.iter_mut().zip(token_ids) {
                if id.is_some() {
                    *frequency = None;
                }
            }
            return Ok(frequencies);
        }
        let mut unique_ids: Vec<u32> = token_ids.iter().copied().flatten().collect();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        let num_rows = posting.num_rows();
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(unique_ids.len());
        for &token_id in &unique_ids {
            let row = token_id as usize;
            if row >= num_rows {
                return Err(Error::index(format!(
                    "FTS token ID {token_id} exceeds the posting table"
                )));
            }
            if let Some(last) = ranges.last_mut()
                && last.end == row
            {
                last.end = row + 1;
            } else {
                ranges.push(row..row + 1);
            }
        }
        let batch = posting.read_ranges(&ranges, Some(&[LENGTH_COL])).await?;
        if batch.num_rows() != unique_ids.len() {
            return Err(Error::index(format!(
                "expected {} FTS metadata rows, got {}",
                unique_ids.len(),
                batch.num_rows()
            )));
        }
        let lengths = stored_posting_lengths(&batch)?;
        for (frequency, id) in frequencies.iter_mut().zip(token_ids) {
            if let Some(id) = id {
                let idx = unique_ids
                    .binary_search(&id)
                    .expect("present token ID must exist in sorted unique list");
                *frequency = Some(u64::from(lengths.value(idx)));
            }
        }
        Ok(frequencies)
    }))
    .buffer_unordered(store.io_parallelism().max(1));
    futures::pin_mut!(partitions);
    let mut totals = vec![Some(0); terms.len()];
    while let Some(frequencies) = partitions.try_next().await? {
        for (total, frequency) in totals.iter_mut().zip(frequencies) {
            *total = add_optional_count(*total, frequency, "document frequency")?;
        }
    }
    Ok(totals)
}

fn supports_stored_posting_lengths(reader: &dyn IndexReader) -> bool {
    reader.schema().field(POSTING_COL).is_some() && reader.schema().field(LENGTH_COL).is_some()
}

fn add_count(left: u64, right: u64, measurement: &str) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| Error::index(format!("FTS {measurement} count overflows u64")))
}

fn add_optional_count(
    left: Option<u64>,
    right: Option<u64>,
    measurement: &str,
) -> Result<Option<u64>> {
    left.zip(right)
        .map(|(left, right)| add_count(left, right, measurement))
        .transpose()
}
