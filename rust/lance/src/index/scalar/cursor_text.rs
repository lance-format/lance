// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{num::NonZeroU32, ops::Range, sync::Arc};

use arrow_array::RecordBatch;
use datafusion::{
    execution::memory_pool::MemoryReservation,
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
};
use futures::{TryStreamExt, stream};
use lance_arrow::iter_str_array;
use lance_core::{
    Error, Result, cache::LanceCache, datatypes::Schema, deepsize::DeepSizeOf,
    utils::tokio::spawn_cpu,
};
use lance_file::reader::{FOOTER_LEN, FileReader, FileReaderOptions, ReaderProjection};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};

use lance_index::scalar::inverted::{
    AdmittedFtsVocabulary, FtsSearchResults, InvertedIndex, PreparedBm25Query, query::Operator,
};
use lance_select::RowAddrMask;

use super::{AdmittedFtsColumn, AdmittedFtsSnapshot, FtsSearchMemory, reserve_bytes};

struct LeasedFrequencies {
    values: Vec<usize>,
    _lease: MemoryReservation,
}

/// A text projection of one residual fragment, bound to the admitted snapshot.
#[doc(hidden)]
pub struct AdmittedFtsText {
    reader: FileReader,
    projection: ReaderProjection,
    memory: Arc<FtsSearchMemory>,
    fragment: u32,
    _workspace: MemoryReservation,
}

impl AdmittedFtsText {
    pub fn num_rows(&self) -> u64 {
        self.reader.num_rows()
    }

    /// Read a prefix of the requested rows without crossing a physical page.
    pub async fn read(&self, rows: Range<u64>, inspection_bytes: u64) -> Result<RecordBatch> {
        self.reader
            .read_cursor_text_page_with(
                rows,
                self.projection.clone(),
                inspection_bytes,
                FtsSearchMemory::is_budget_error,
            )
            .await
    }

    /// Stream one contiguous, admitted residual scoring window in row order.
    pub fn into_stream(
        self,
        rows: Range<u64>,
        batch_rows: NonZeroU32,
        inspection_bytes: u64,
    ) -> Result<SendableRecordBatchStream> {
        if rows.start > rows.end || rows.end > self.num_rows() {
            return Err(Error::invalid_input(
                "residual FTS window is outside the data file",
            ));
        }
        let schema = Arc::new(arrow_schema::Schema::from(self.projection.schema.as_ref()));
        let stream = stream::try_unfold((self, rows), move |(reader, mut rows)| async move {
            if rows.is_empty() {
                return Ok::<_, Error>(None);
            }
            let end = rows.end.min(rows.start + u64::from(batch_rows.get()));
            let batch = reader.read(rows.start..end, inspection_bytes).await?;
            rows.start += batch.num_rows() as u64;
            Ok(Some((batch, (reader, rows))))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream.map_err(datafusion::error::DataFusionError::from),
        )))
    }

    /// Count the whole residual fragment before applying any candidate mask.
    /// Terms must be unique so each document contributes once per term.
    pub async fn accumulate_bm25_stats(
        &self,
        analyzer: &Arc<InvertedIndex>,
        terms: &[String],
        frequencies: &mut [usize],
        batch_rows: NonZeroU32,
        inspection_bytes: u64,
    ) -> Result<(u64, usize)> {
        analyzer.validate_admitted_row_documents(self.memory.as_ref())?;
        if terms.len() != frequencies.len() {
            return Err(Error::invalid_input(
                "residual FTS statistics vocabulary mismatch",
            ));
        }
        if terms.iter().any(String::is_empty) {
            return Err(Error::invalid_input(
                "residual FTS statistics require unique non-empty vocabulary terms",
            ));
        }
        let vocabulary = Arc::new(AdmittedFtsVocabulary::try_new(
            terms.iter().map(String::as_str),
            &self.memory,
        )?);
        if vocabulary.unique_len() != terms.len() {
            return Err(Error::invalid_input(
                "residual FTS statistics require unique non-empty vocabulary terms",
            ));
        }
        let freq_lease = self.memory.reservation();
        let freq_bytes = frequencies
            .len()
            .checked_mul(size_of::<usize>())
            .ok_or_else(unsupported)?;
        reserve_bytes(Some(&freq_lease), freq_bytes)?;
        let mut leased_freqs = LeasedFrequencies {
            values: frequencies.to_vec(),
            _lease: freq_lease,
        };
        let mut start = 0;
        let mut tokens = 0_u64;
        let mut docs = 0_usize;
        while start < self.num_rows() {
            let end = self.num_rows().min(start + u64::from(batch_rows.get()));
            let batch = self.read(start..end, inspection_bytes).await?;
            start += batch.num_rows() as u64;
            let analyzer = analyzer.clone();
            let vocabulary = vocabulary.clone();
            let memory = self.memory.clone();
            let (next_freqs, next_tokens, next_docs) = spawn_cpu(move || {
                let mut cur_tokens = tokens;
                let mut cur_docs = docs;
                let mut scanner = analyzer.admitted_residual_scanner(
                    vocabulary.as_ref(),
                    false,
                    memory.as_ref(),
                )?;
                for value in iter_str_array(batch.column(0).as_ref()).flatten() {
                    let document = scanner.scan_document(value, memory.as_ref())?;
                    let length = document.length();
                    if length > 0 {
                        cur_tokens = cur_tokens.checked_add(length).ok_or_else(unsupported)?;
                        cur_docs = cur_docs.checked_add(1).ok_or_else(unsupported)?;
                        for (total, count) in
                            leased_freqs.values.iter_mut().zip(document.frequencies())
                        {
                            *total = total
                                .checked_add(usize::from(count != 0))
                                .ok_or_else(unsupported)?;
                        }
                    }
                }
                Result::Ok((leased_freqs, cur_tokens, cur_docs))
            })
            .await?;
            leased_freqs = next_freqs;
            tokens = next_tokens;
            docs = next_docs;
        }
        frequencies.copy_from_slice(&leased_freqs.values);
        Ok((tokens, docs))
    }

    /// Score every residual Match or Phrase hit within one fragment window.
    #[allow(clippy::too_many_arguments)]
    pub async fn score_bm25_window(
        self,
        rows: Range<u64>,
        analyzer: &Arc<InvertedIndex>,
        prepared: &Arc<PreparedBm25Query>,
        operator: Operator,
        phrase_slop: Option<u32>,
        boost: f32,
        mask: &Arc<RowAddrMask>,
        batch_rows: NonZeroU32,
        inspection_bytes: u64,
    ) -> Result<FtsSearchResults<(u64, f32)>> {
        let memory = self.memory.clone();
        analyzer.validate_admitted_row_documents(memory.as_ref())?;
        if !prepared.matches_budget(memory.as_ref()) {
            return Err(Error::invalid_input(
                "the prepared FTS scorer requires the same budget used to open its index",
            ));
        }
        if !boost.is_finite() || boost < 0.0 {
            return Err(Error::invalid_input(
                "residual BM25 scorer has incompatible input",
            ));
        }
        let terms = prepared.tokens().as_ref().into_iter().map(String::as_str);
        let vocabulary = Arc::new(AdmittedFtsVocabulary::try_new(terms, &memory)?);
        let base = u64::from(self.fragment) << 32;
        let mut current = rows.start;
        let mut input = self.into_stream(rows, batch_rows, inspection_bytes)?;
        let mut results = FtsSearchResults::with_capacity(0, Some(memory.as_ref()))?;
        while let Some(batch) = input.try_next().await? {
            let batch_start = current;
            current += batch.num_rows() as u64;
            let analyzer = analyzer.clone();
            let prepared = prepared.clone();
            let vocabulary = vocabulary.clone();
            let mask = mask.clone();
            let memory = memory.clone();
            results = spawn_cpu(move || {
                let mut scanner = analyzer.admitted_residual_scanner(
                    vocabulary.as_ref(),
                    phrase_slop.is_some(),
                    memory.as_ref(),
                )?;
                for (row_offset, value) in
                    (batch_start..).zip(iter_str_array(batch.column(0).as_ref()))
                {
                    let address = base | row_offset;
                    if let Some(value) = value.filter(|_| mask.selected(address)) {
                        let document = scanner.scan_document(value, memory.as_ref())?;
                        if let Some(score) = document.score_bm25(
                            prepared.as_ref(),
                            operator,
                            phrase_slop,
                            boost,
                            memory.as_ref(),
                        )? {
                            results.push((address, score))?;
                        }
                    }
                }
                Result::Ok(results)
            })
            .await?;
        }
        Ok(results)
    }
}

fn unsupported() -> Error {
    Error::backpressure("FTS cursor requires a committed scalar V2.2 residual text source")
}

impl AdmittedFtsSnapshot<'_> {
    /// Open the text source only if this fragment is outside the column's
    /// committed native coverage in the verified generation.
    #[doc(hidden)]
    pub async fn open_residual_text(
        &self,
        column: &str,
        fragment_id: u32,
    ) -> Result<AdmittedFtsText> {
        let selected = self.select_column_with_residual(column)?;
        self.open_residual_text_for_column(&selected, fragment_id)
            .await
    }

    /// Open a residual text source using an already-resolved [`AdmittedFtsColumn`]
    /// bound to this snapshot, avoiding repeated column-path resolution.
    #[doc(hidden)]
    pub async fn open_residual_text_for_column(
        &self,
        column: &AdmittedFtsColumn,
        fragment_id: u32,
    ) -> Result<AdmittedFtsText> {
        if !column.belongs_to(self) {
            return Err(Error::invalid_input(
                "admitted FTS column does not belong to this snapshot",
            ));
        }
        if self.has_mem_wal()? {
            return Err(Error::backpressure(
                "admitted FTS does not support active MemWAL overlays",
            ));
        }
        let field = self
            .dataset
            .schema()
            .fields
            .iter()
            .find(|field| field.id == column.field_id())
            .filter(|field| {
                !self.dataset.is_external_fts_field(field.id)
                    && field.children.is_empty()
                    && matches!(field.logical_type.as_str(), "string" | "large_string")
            })
            .ok_or_else(unsupported)?;
        if column.segments().iter().any(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|coverage| coverage.contains(fragment_id))
        }) {
            return Err(unsupported());
        }
        let fragment = self
            .dataset
            .fragments()
            .iter()
            .find(|fragment| fragment.id == u64::from(fragment_id))
            .filter(|fragment| fragment.deletion_file.is_none() && fragment.overlays.is_empty())
            .ok_or_else(unsupported)?;
        let rows = fragment
            .physical_rows
            .map(|rows| rows as u64)
            .filter(|&rows| rows <= u64::from(u32::MAX) + 1)
            .ok_or_else(unsupported)?;
        let mut files = fragment
            .files
            .iter()
            .filter(|file| file.fields.contains(&field.id));
        let file = files.next().ok_or_else(unsupported)?;
        if files.next().is_some()
            || file.base_id.is_some()
            || (file.file_major_version, file.file_minor_version) != (2, 2)
            || file.fields.len() != file.column_indices.len()
        {
            return Err(unsupported());
        }
        let mut matching = file
            .fields
            .iter()
            .zip(file.column_indices.iter())
            .filter(|(id, _)| **id == field.id);
        let (_, &physical) = matching.next().ok_or_else(unsupported)?;
        if matching.next().is_some() || physical < 0 {
            return Err(unsupported());
        }

        let workspace = self.memory.reservation();
        let bytes = file
            .path
            .len()
            .checked_add(self.dataset.uri().len())
            .and_then(|bytes| bytes.checked_add(field.deep_size_of()))
            .and_then(|bytes| bytes.checked_mul(16))
            .and_then(|bytes| bytes.checked_add(16 * 1024))
            .ok_or_else(unsupported)?;
        reserve_bytes(Some(&workspace), bytes)?;
        let (store, path) = self.dataset.resolve_data_file_location(file).await?;
        // Only the standard queue admits payload reads, whatever the store prefers.
        let config = SchedulerConfig {
            use_lite_scheduler: Some(false),
            ..SchedulerConfig::max_bandwidth(&store)
        };
        let scheduler = ScanScheduler::new(store, config)
            .open_file_with_payload_read_budget(
                &path,
                0,
                &file.file_size_bytes,
                self.memory.clone(),
            )
            .await?
            .with_metadata_read_size(FOOTER_LEN)?;
        let projection = ReaderProjection {
            schema: Arc::new(Schema {
                fields: vec![field.clone()],
                metadata: Default::default(),
            }),
            column_indices: vec![physical as u32],
        };
        let reader = FileReader::try_open(
            scheduler,
            Some(projection.clone()),
            Arc::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await?;
        if reader.num_rows() != rows
            || !reader.schema().field_by_id(field.id).is_some_and(|stored| {
                stored.children.is_empty() && stored.logical_type == field.logical_type
            })
        {
            return Err(unsupported());
        }
        Ok(AdmittedFtsText {
            reader,
            projection,
            memory: self.memory.clone(),
            fragment: fragment_id,
            _workspace: workspace,
        })
    }
}
