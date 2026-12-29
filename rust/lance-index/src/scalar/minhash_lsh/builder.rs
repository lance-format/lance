// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Building the index files: signing text batches on the CPU pool, writing
//! `signatures.lance`, and sorting the (band key, doc id) records into
//! `bands.lance` with an external sort that spills to local temporary files.

use crate::scalar::RowAddrTranslatorRef;
use std::cmp::Reverse;
use std::path::{Path, PathBuf};

use lance_arrow::iter_str_array;
use lance_datafusion_exec::exec::LanceExecutionOptions;
use tokio::sync::mpsc;

use super::index::{scan_rows, signature_columns};
use super::*;
use crate::progress::{IndexBuildProgress, NoopIndexBuildProgress};

/// Signatures and band keys of one input batch, for rows that have tokens.
struct SignedBatch {
    row_ids: Vec<u64>,
    /// `row_ids.len() * num_hashes` values.
    signatures: Vec<SignatureValue>,
    /// `row_ids.len() * num_bands` keys.
    band_keys: Vec<u64>,
}

fn sign_batch(mut generator: SignatureGenerator, batch: RecordBatch) -> Result<SignedBatch> {
    let row_ids = batch
        .column_by_name(ROW_ADDR)
        .and_then(|column| column.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "MinHash LSH training data must contain a non-null UInt64 column {ROW_ADDR}"
            ))
        })?;
    let values = batch.column_by_name(VALUE_COLUMN_NAME).ok_or_else(|| {
        Error::invalid_input(format!(
            "MinHash LSH training data must contain a column {VALUE_COLUMN_NAME}"
        ))
    })?;
    let num_rows = batch.num_rows();
    let mut signed = SignedBatch {
        row_ids: Vec::with_capacity(num_rows),
        signatures: Vec::with_capacity(num_rows * generator.num_hashes()),
        band_keys: Vec::with_capacity(num_rows * generator.num_bands()),
    };
    let mut signature = vec![SignatureValue::MAX; generator.num_hashes()];
    for (row, text) in iter_str_array(values.as_ref()).enumerate() {
        if let Some(text) = text
            && generator.signature(text, &mut signature)
        {
            signed.row_ids.push(row_ids.value(row));
            signed.signatures.extend_from_slice(&signature);
            generator.band_keys(&signature, &mut signed.band_keys);
        }
    }
    Ok(signed)
}

/// Signed batches computed from text batches, `num_cpus` batches in flight.
fn text_signed_batches(
    data: SendableRecordBatchStream,
    generator: SignatureGenerator,
) -> impl Stream<Item = Result<SignedBatch>> + Send {
    data.map(move |batch| {
        let generator = generator.clone();
        async move {
            let batch = batch?;
            spawn_cpu(move || sign_batch(generator, batch)).await
        }
    })
    .buffered(get_num_compute_intensive_cpus())
}

/// How the row ids of an existing signature table are carried into a
/// rebuilt segment.
pub(super) enum RowIdTransform<'a> {
    /// Keep every row with its row id.
    Keep,
    /// Keep only the rows the filter selects.
    Filter(&'a OldIndexDataFilter),
    /// Rewrite row ids through the translator, dropping rows it deletes.
    Remap(RowAddrTranslatorRef<'a>),
}

impl RowIdTransform<'_> {
    /// The row id each input row keeps, or `None` for rows to drop.
    ///
    /// Stored row ids predate any deferred compaction the segment was opened
    /// with, so `frag_reuse_index` first brings them into the current address
    /// space, which is the space the filter or mapping is expressed in. A
    /// remap translates one batch at a time through the translator.
    async fn apply(
        &self,
        row_ids: &UInt64Array,
        frag_reuse_index: Option<&MinHashRemapper>,
    ) -> Result<Vec<Option<u64>>> {
        let mut row_ids: Vec<Option<u64>> = match frag_reuse_index {
            None => row_ids.values().iter().copied().map(Some).collect(),
            Some(MinHashRemapper::Legacy(remapper)) => row_ids
                .values()
                .iter()
                .map(|&row_id| remapper.remap_row_id(row_id))
                .collect(),
            Some(MinHashRemapper::Batch(batch_remapper)) => {
                let mut translated = Vec::with_capacity(row_ids.len());
                for chunk in row_ids.values().chunks(MINHASH_BATCH_REMAP_CHUNK_SIZE) {
                    translated.extend(remap_row_ids_async(batch_remapper.as_ref(), chunk).await?);
                }
                translated
            }
        };
        match self {
            Self::Keep => {}
            Self::Filter(filter) => {
                let keep = filter.filter_row_ids(&UInt64Array::from(row_ids.clone()));
                for (row_id, keep) in row_ids.iter_mut().zip(keep.iter()) {
                    if !keep.unwrap_or(false) {
                        *row_id = None;
                    }
                }
            }
            Self::Remap(translator) => {
                let current: Vec<u64> = row_ids.iter().flatten().copied().collect();
                let resolved = translator.resolve(current).await?;
                resolved.remap_in_place(&mut row_ids);
            }
        }
        Ok(row_ids)
    }
}

/// An existing signature table whose surviving rows are carried into a
/// rebuilt segment.
pub(super) struct SignatureSource<'a> {
    pub reader: Arc<dyn IndexReader>,
    pub num_docs: usize,
    /// The deferred compactions the segment was opened with; see
    /// [`RowIdTransform::apply`].
    pub frag_reuse_index: Option<MinHashRemapper>,
    pub transform: RowIdTransform<'a>,
}

type SignedBatchStream<'a> = Pin<Box<dyn Stream<Item = Result<SignedBatch>> + Send + 'a>>;

impl SignatureSource<'_> {
    fn signed_batches(&self, generator: SignatureGenerator) -> SignedBatchStream<'_> {
        let num_hashes = generator.num_hashes();
        let batches = scan_rows(
            self.reader.clone(),
            0,
            self.num_docs,
            rows_per_batch(signature_row_bytes(num_hashes)),
            None,
        );
        let transform = &self.transform;
        let frag_reuse_index = self.frag_reuse_index.as_ref();
        let stream = batches
            .map(move |batch| {
                let generator = generator.clone();
                async move {
                    let (batch, _) = batch?;
                    // Row id filtering needs the transform, which cannot move
                    // into the CPU task, so it runs here, one batch at a time;
                    // band keys are computed there.
                    let (row_ids, _) = signature_columns(&batch, num_hashes)?;
                    let kept = transform.apply(row_ids, frag_reuse_index).await?;
                    spawn_cpu(move || resign_batch(generator, batch, kept)).await
                }
            })
            .buffered(get_num_compute_intensive_cpus());
        Box::pin(stream)
    }
}

/// Build a signed batch from stored signatures, keeping the rows whose entry
/// in `row_ids` is `Some` (the row id to store).
fn resign_batch(
    generator: SignatureGenerator,
    batch: RecordBatch,
    row_ids: Vec<Option<u64>>,
) -> Result<SignedBatch> {
    let num_hashes = generator.num_hashes();
    let (_, signatures) = signature_columns(&batch, num_hashes)?;
    let kept = row_ids.iter().filter(|row_id| row_id.is_some()).count();
    let mut signed = SignedBatch {
        row_ids: Vec::with_capacity(kept),
        signatures: Vec::with_capacity(kept * num_hashes),
        band_keys: Vec::with_capacity(kept * generator.num_bands()),
    };
    for (row_id, signature) in row_ids.iter().zip(signatures.chunks_exact(num_hashes)) {
        let Some(row_id) = row_id else {
            continue;
        };
        signed.row_ids.push(*row_id);
        signed.signatures.extend_from_slice(signature);
        generator.band_keys(signature, &mut signed.band_keys);
    }
    Ok(signed)
}

fn signatures_batch(
    schema: &SchemaRef,
    row_ids: Vec<u64>,
    signatures: Vec<SignatureValue>,
    num_hashes: i32,
) -> Result<RecordBatch> {
    let values: ArrayRef = Arc::new(UInt16Array::from(signatures));
    let signatures = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::UInt16, false)),
        num_hashes,
        values,
        None,
    )?;
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(row_ids)) as ArrayRef,
            Arc::new(signatures) as ArrayRef,
        ],
    )?)
}

/// Streams ascending (band key, doc id) rows into `bands.lance` and records
/// the page table as rows are written.
struct BandsWriter {
    writer: Box<dyn IndexWriter>,
    page_rows: usize,
    rows_written: usize,
    /// Key of the most recently written row, for the trailing partial page.
    last_key: Option<u64>,
    page_max_keys: Vec<u64>,
}

impl BandsWriter {
    /// Write one batch of ascending records and extend the page table.
    async fn write_batch(&mut self, keys: Vec<u64>, doc_ids: Vec<u32>) -> Result<()> {
        // Only the rows that end a page matter; this runs on the serial
        // write path, so step to them instead of testing every row.
        let mut page_end = self.page_rows - self.rows_written % self.page_rows;
        while page_end <= keys.len() {
            self.page_max_keys.push(keys[page_end - 1]);
            page_end += self.page_rows;
        }
        self.rows_written += keys.len();
        if let Some(last) = keys.last() {
            self.last_key = Some(*last);
        }
        let batch = RecordBatch::try_new(
            BANDS_SCHEMA.clone(),
            vec![
                Arc::new(UInt64Array::from(keys)) as ArrayRef,
                Arc::new(UInt32Array::from(doc_ids)) as ArrayRef,
            ],
        )?;
        self.writer.write_record_batch(batch).await?;
        Ok(())
    }

    async fn finish(mut self, params: &MinHashLshIndexParams, num_docs: u64) -> Result<IndexFile> {
        if !self.rows_written.is_multiple_of(self.page_rows)
            && let Some(last_key) = self.last_key
        {
            self.page_max_keys.push(last_key);
        }
        let mut page_table = Vec::with_capacity(self.page_max_keys.len() * 8);
        for key in &self.page_max_keys {
            page_table.extend_from_slice(&key.to_le_bytes());
        }
        let page_table_buffer = self
            .writer
            .add_global_buffer(Bytes::from(page_table))
            .await?;
        self.writer
            .finish_with_metadata(HashMap::from([
                (DETAILS_META_KEY.to_string(), params.details_hex()?),
                (
                    INDEX_VERSION_META_KEY.to_string(),
                    MINHASH_LSH_INDEX_VERSION.to_string(),
                ),
                (PAGE_ROWS_META_KEY.to_string(), self.page_rows.to_string()),
                (
                    PAGE_TABLE_BUFFER_META_KEY.to_string(),
                    page_table_buffer.to_string(),
                ),
                (NUM_DOCS_META_KEY.to_string(), num_docs.to_string()),
            ]))
            .await
    }
}

/// The temporary directory holding the spill files of one build, removed
/// when the last run referencing it is dropped. Every spill is accounted
/// against the configured limit before it is written, so a build that
/// cannot fit fails with a clear error.
struct SpillDir {
    dir: tempfile::TempDir,
    limit_bytes: u64,
    written_bytes: AtomicU64,
}

impl SpillDir {
    fn create(limit_bytes: u64) -> Result<Self> {
        let base = std::env::temp_dir();
        let dir = tempfile::Builder::new()
            .prefix("lance-minhash-lsh-")
            .tempdir_in(&base)
            .map_err(|err| {
                Error::io(format!(
                    "cannot create the MinHash LSH spill directory in {}: {err}",
                    base.display()
                ))
            })?;
        Ok(Self {
            dir,
            limit_bytes,
            written_bytes: AtomicU64::new(0),
        })
    }

    /// Account `bytes` of a new run against the limit.
    fn reserve(&self, bytes: u64) -> Result<()> {
        let written = self.written_bytes.fetch_add(bytes, Ordering::SeqCst);
        if written + bytes > self.limit_bytes {
            return Err(Error::io(format!(
                "MinHash LSH build needs {} bytes of temporary disk in {} ({written} already written) but LANCE_MAX_TEMP_DIRECTORY_SIZE limits it to {}",
                written + bytes,
                self.dir.path().display(),
                self.limit_bytes
            )));
        }
        Ok(())
    }

    fn run_path(&self, run: usize) -> PathBuf {
        self.dir.path().join(format!("run-{run}.bin"))
    }
}

/// A sorted run of (band key, doc id) records in a spill file, with the row
/// at which each key-range partition starts (one entry per partition plus
/// the row count; see [`RunSorter::collect`] for the number of partitions).
struct SpilledRun {
    dir: Arc<SpillDir>,
    run: usize,
    partition_starts: Vec<usize>,
}

impl SpilledRun {
    /// Rows of this run that hold `partitions`.
    fn rows(&self, partitions: &Range<usize>) -> Range<usize> {
        self.partition_starts[partitions.start]..self.partition_starts[partitions.end]
    }

    /// Merge every `2^steps` adjacent partitions into one. The starts are
    /// cumulative, so the coarser map is every `2^steps`-th entry.
    fn coarsen(&mut self, steps: u32) {
        if steps > 0 {
            self.partition_starts = self
                .partition_starts
                .iter()
                .step_by(1 << steps)
                .copied()
                .collect();
        }
    }
}

/// Write sorted records to `path` as little-endian (key, doc id) pairs.
fn write_spill_records(path: &Path, records: &[(u64, u32)]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let records_per_write = rows_per_batch(BAND_ROW_BYTES);
    let mut bytes = Vec::with_capacity(records_per_write.min(records.len()) * BAND_ROW_BYTES);
    for chunk in records.chunks(records_per_write) {
        bytes.clear();
        for (key, doc_id) in chunk {
            bytes.extend_from_slice(&key.to_le_bytes());
            bytes.extend_from_slice(&doc_id.to_le_bytes());
        }
        file.write_all(&bytes)?;
    }
    Ok(())
}

/// Read the records of `rows` back from a spill file.
fn read_spill_records(path: &Path, rows: Range<usize>) -> std::io::Result<Vec<(u64, u32)>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    file.seek(SeekFrom::Start((rows.start * BAND_ROW_BYTES) as u64))?;
    let mut bytes = vec![0u8; rows.len() * BAND_ROW_BYTES];
    file.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<BAND_ROW_BYTES>()
        .0
        .iter()
        .map(|record| {
            let (key, doc_id) = record.split_at(8);
            (
                u64::from_le_bytes(key.try_into().expect("8-byte key")),
                u32::from_le_bytes(doc_id.try_into().expect("4-byte doc id")),
            )
        })
        .collect())
}

/// Key-range partition of a record: its band id, then the high bits of the
/// band hash, so partitions are contiguous in key order and every band's
/// records spread evenly over `partitions_per_band` of them.
fn spill_partition(key: u64, partitions_per_band: usize) -> usize {
    let band = (key >> 56) as usize;
    let hash = key & 0x00FF_FFFF_FFFF_FFFF;
    band * partitions_per_band + ((hash as u128 * partitions_per_band as u128) >> 56) as usize
}

/// Sort one run and write it to a spill file.
async fn spill_run(
    dir: Arc<SpillDir>,
    run: usize,
    records: Vec<(u64, u32)>,
    partitions_per_band: usize,
) -> Result<SpilledRun> {
    let (records, partition_starts) = spawn_cpu(move || {
        let mut records = records;
        records.par_sort_unstable();
        let partition_starts: Vec<usize> = (0..=SPILL_PARTITIONS)
            .map(|partition| {
                records.partition_point(|record| {
                    spill_partition(record.0, partitions_per_band) < partition
                })
            })
            .collect();
        Ok::<_, Error>((records, partition_starts))
    })
    .await?;
    dir.reserve((records.len() * BAND_ROW_BYTES) as u64)?;
    let path = dir.run_path(run);
    // Blocking file IO stays off the runtime workers.
    tokio::task::spawn_blocking(move || write_spill_records(&path, &records))
        .await
        .map_err(|err| Error::internal(format!("spill write task failed: {err}")))?
        .map_err(|err| Error::io(format!("cannot write MinHash LSH spill file: {err}")))?;
    Ok(SpilledRun {
        dir,
        run,
        partition_starts,
    })
}

/// Collects (band key, doc id) records into sorted runs: in memory until
/// `run_records` are held, then spilled to disk while signing continues.
struct RunSorter {
    run: Vec<(u64, u32)>,
    run_records: usize,
    spill_limit_bytes: u64,
    partitions_per_band: usize,
    /// Bytes the partition maps of the spilled runs may hold together.
    partition_map_bytes: usize,
    /// The maps are held at `SPILL_PARTITIONS >> shift` partitions.
    shift: u32,
    /// Created by the first spill and shared with every run and spill task.
    spill_dir: Option<Arc<SpillDir>>,
    /// Runs being sorted and written, oldest first; at most
    /// [`MAX_INFLIGHT_SPILLS`] so the backlog of full runs stays bounded.
    spills: FuturesOrdered<lance_core::utils::tokio::JoinHandle<Result<SpilledRun>>>,
    spilled: Vec<SpilledRun>,
}

impl RunSorter {
    async fn push(&mut self, keys: &[u64], doc_id: u32) -> Result<()> {
        self.run.extend(keys.iter().map(|&key| (key, doc_id)));
        if self.run.len() < self.run_records {
            return Ok(());
        }
        let records = std::mem::replace(&mut self.run, Vec::with_capacity(self.run_records));
        self.spill(records)?;
        if self.spills.len() >= MAX_INFLIGHT_SPILLS
            && let Some(spilled) = self.spills.next().await
        {
            self.collect(spilled)?;
        }
        Ok(())
    }

    /// Take a finished spill. Every run keeps its partition map until the
    /// merge, so the maps of all runs share one budget: when they outgrow
    /// it, every map merges adjacent partitions. The merge groups only get
    /// coarser, and a group larger than its budget is streamed; at the
    /// default budgets the spill limit is reached before any map coarsens.
    fn collect(
        &mut self,
        spilled: std::result::Result<Result<SpilledRun>, tokio::task::JoinError>,
    ) -> Result<()> {
        let mut run = joined_spill(spilled)?;
        run.coarsen(self.shift);
        self.spilled.push(run);
        let map_bytes = |shift: u32| {
            self.spilled.len() * ((SPILL_PARTITIONS >> shift) + 1) * size_of::<usize>()
        };
        let mut shift = self.shift;
        while shift < SPILL_PARTITIONS.trailing_zeros()
            && map_bytes(shift) > self.partition_map_bytes
        {
            shift += 1;
        }
        for run in &mut self.spilled {
            run.coarsen(shift - self.shift);
        }
        self.shift = shift;
        Ok(())
    }

    fn spill(&mut self, records: Vec<(u64, u32)>) -> Result<()> {
        let dir = match &self.spill_dir {
            Some(dir) => dir.clone(),
            None => self
                .spill_dir
                .insert(Arc::new(SpillDir::create(self.spill_limit_bytes)?))
                .clone(),
        };
        let run = self.spilled.len() + self.spills.len();
        self.spills
            .push_back(lance_core::utils::tokio::spawn(spill_run(
                dir,
                run,
                records,
                self.partitions_per_band,
            )));
        Ok(())
    }

    /// Sort the last run and wait for every spill.
    async fn finish(mut self) -> Result<SortedRuns> {
        if self.spill_dir.is_none() {
            let mut run = self.run;
            return spawn_cpu(move || {
                run.par_sort_unstable();
                Ok(SortedRuns::Resident(run))
            })
            .await;
        }
        if !self.run.is_empty() {
            let run = std::mem::take(&mut self.run);
            self.spill(run)?;
        }
        while let Some(spilled) = self.spills.next().await {
            self.collect(spilled)?;
        }
        Ok(SortedRuns::Spilled(self.spilled.into()))
    }
}

/// Unwrap a finished spill task, surfacing a panicked or cancelled task as an error.
fn joined_spill(
    spilled: std::result::Result<Result<SpilledRun>, tokio::task::JoinError>,
) -> Result<SpilledRun> {
    spilled.map_err(|err| Error::internal(format!("spill task failed: {err}")))?
}

/// Sorted (band key, doc id) records ready to be written.
enum SortedRuns {
    /// Everything fit in one in-memory run.
    Resident(Vec<(u64, u32)>),
    /// Several runs spilled to temporary files, merged while writing.
    Spilled(Arc<[SpilledRun]>),
}

/// Records of `partitions` over every run.
fn group_records(runs: &[SpilledRun], partitions: &Range<usize>) -> usize {
    runs.iter().map(|run| run.rows(partitions).len()).sum()
}

/// Split the partitions of the runs' maps into contiguous groups of at most
/// `budget_records` records each; a partition larger than that forms a group
/// of its own.
fn merge_groups(runs: &[SpilledRun], budget_records: usize) -> Vec<Range<usize>> {
    let partitions = runs.first().map_or(0, |run| run.partition_starts.len() - 1);
    let mut groups = Vec::new();
    let mut start = 0;
    let mut records = 0usize;
    for partition in 0..partitions {
        let partition_records = group_records(runs, &(partition..partition + 1));
        if records + partition_records > budget_records && start < partition {
            groups.push(start..partition);
            start = partition;
            records = 0;
        }
        records += partition_records;
    }
    if start < partitions {
        groups.push(start..partitions);
    }
    groups
}

/// Gather the records of `partitions` from every run, sort them and split
/// them into the key and doc id columns.
async fn merge_group(
    runs: &[SpilledRun],
    partitions: Range<usize>,
) -> Result<(Vec<u64>, Vec<u32>)> {
    let mut records: Vec<(u64, u32)> =
        Vec::with_capacity(runs.iter().map(|run| run.rows(&partitions).len()).sum());
    let reads: Vec<_> = runs
        .iter()
        .filter_map(|run| {
            let rows = run.rows(&partitions);
            if rows.is_empty() {
                return None;
            }
            let path = run.dir.run_path(run.run);
            // Spill reads are blocking file IO, kept off the runtime workers.
            Some(async move {
                tokio::task::spawn_blocking(move || read_spill_records(&path, rows))
                    .await
                    .map_err(|err| Error::internal(format!("spill read task failed: {err}")))?
                    .map_err(|err| Error::io(format!("cannot read MinHash LSH spill file: {err}")))
            })
        })
        .collect();
    let mut chunks = futures::stream::iter(reads).buffered(READ_CONCURRENCY);
    while let Some(chunk) = chunks.try_next().await? {
        records.extend(chunk);
    }
    spawn_cpu(move || {
        records.sort_unstable();
        Ok::<_, Error>(records.into_iter().unzip())
    })
    .await
}

/// A run's rows of one merge group, read one chunk at a time.
struct SpillCursor {
    path: PathBuf,
    /// Rows not read yet.
    rows: Range<usize>,
    chunk: Vec<(u64, u32)>,
    pos: usize,
}

impl SpillCursor {
    async fn refill(&mut self, chunk_records: usize) -> Result<()> {
        let to = (self.rows.start + chunk_records).min(self.rows.end);
        let rows = self.rows.start..to;
        self.rows.start = to;
        let path = self.path.clone();
        // Spill reads are blocking file IO, kept off the runtime workers.
        self.chunk = tokio::task::spawn_blocking(move || read_spill_records(&path, rows))
            .await
            .map_err(|err| Error::internal(format!("spill read task failed: {err}")))?
            .map_err(|err| Error::io(format!("cannot read MinHash LSH spill file: {err}")))?;
        self.pos = 0;
        Ok(())
    }
}

/// Merge the records of `partitions` from every run in key order while
/// holding one chunk per run, for a group larger than the memory budget: a
/// duplicate cluster puts every one of its documents into the same partition
/// of each band, and a partition cannot be split. The chunks together hold
/// half the budget however many runs there are (a small budget over many
/// runs just reads in small pieces); output batches take the other half.
/// Runs of equal keys are copied as whole blocks, so a large bucket costs
/// one heap step per chunk rather than per record. Batches are sent in
/// order to `output`.
async fn stream_merge_group(
    runs: &[SpilledRun],
    partitions: Range<usize>,
    budget_records: usize,
    output: mpsc::Sender<Result<(Vec<u64>, Vec<u32>)>>,
) -> Result<()> {
    let mut cursors: Vec<SpillCursor> = runs
        .iter()
        .filter_map(|run| {
            let rows = run.rows(&partitions);
            (!rows.is_empty()).then(|| SpillCursor {
                path: run.dir.run_path(run.run),
                rows,
                chunk: Vec::new(),
                pos: 0,
            })
        })
        .collect();
    let chunk_records = (budget_records / (2 * cursors.len().max(1))).max(1);
    for cursor in &mut cursors {
        cursor.refill(chunk_records).await?;
    }
    let mut heap: BinaryHeap<Reverse<(u64, u32, usize)>> = cursors
        .iter()
        .enumerate()
        .filter_map(|(index, cursor)| {
            cursor
                .chunk
                .first()
                .map(|&(key, doc_id)| Reverse((key, doc_id, index)))
        })
        .collect();
    let batch_records = rows_per_batch(BAND_ROW_BYTES)
        .min(budget_records / 2)
        .max(1);
    let mut keys: Vec<u64> = Vec::with_capacity(batch_records);
    let mut doc_ids: Vec<u32> = Vec::with_capacity(batch_records);
    while let Some(Reverse((key, _, index))) = heap.pop() {
        // The records of `key` are a prefix of the sorted chunk from `pos`;
        // the block ends where another run's records of the same key would
        // come first (never, since every run holds a contiguous range of doc
        // ids, but the merge does not rely on it).
        let next_doc_id = match heap.peek() {
            Some(Reverse((next_key, next_doc_id, _))) if *next_key == key => Some(*next_doc_id),
            _ => None,
        };
        let cursor = &mut cursors[index];
        let block = cursor.chunk[cursor.pos..]
            .partition_point(|record| {
                record.0 == key && next_doc_id.is_none_or(|next| record.1 < next)
            })
            .min(batch_records - keys.len());
        for &(key, doc_id) in &cursor.chunk[cursor.pos..cursor.pos + block] {
            keys.push(key);
            doc_ids.push(doc_id);
        }
        cursor.pos += block;
        if keys.len() == batch_records {
            send_batch(
                &output,
                std::mem::replace(&mut keys, Vec::with_capacity(batch_records)),
                std::mem::replace(&mut doc_ids, Vec::with_capacity(batch_records)),
            )
            .await?;
        }
        if cursor.pos == cursor.chunk.len() && !cursor.rows.is_empty() {
            cursor.refill(chunk_records).await?;
        }
        if let Some(&(key, doc_id)) = cursor.chunk.get(cursor.pos) {
            heap.push(Reverse((key, doc_id, index)));
        }
    }
    if !keys.is_empty() {
        send_batch(&output, keys, doc_ids).await?;
    }
    Ok(())
}

/// Hand one batch of ascending records to the bands writer.
async fn send_batch(
    output: &mpsc::Sender<Result<(Vec<u64>, Vec<u32>)>>,
    keys: Vec<u64>,
    doc_ids: Vec<u32>,
) -> Result<()> {
    output
        .send(Ok((keys, doc_ids)))
        .await
        .map_err(|_| Error::internal("bands writer stopped before the merge finished"))
}

/// Builds the two index files from a stream of `value` (text) and `_rowid`
/// batches.
pub struct MinHashLshIndexBuilder {
    params: MinHashLshIndexParams,
    page_rows: usize,
    /// Maximum records held in memory before a sort run is spilled.
    sort_run_records: usize,
    /// Records merged as one group while writing the bands file.
    merge_group_records: usize,
    /// Temporary disk space one build may use for its spill files.
    spill_limit_bytes: u64,
}

impl MinHashLshIndexBuilder {
    /// A builder with the memory budget and the temporary disk limit of the
    /// DataFusion-backed index builds (`LANCE_MEM_POOL_SIZE`,
    /// `LANCE_MAX_TEMP_DIRECTORY_SIZE`).
    pub fn try_new(params: MinHashLshIndexParams) -> Result<Self> {
        params.validate()?;
        let options = LanceExecutionOptions::default();
        // The runs (the one being filled plus the in-flight spills) get three
        // fifths of the memory budget, the merge groups the rest.
        let memory_bytes = options.mem_pool_size() as usize;
        let record_bytes = std::mem::size_of::<(u64, u32)>();
        let sort_run_records = memory_bytes * 3 / 5 / (MAX_INFLIGHT_SPILLS + 1) / record_bytes;
        let merge_group_records = memory_bytes * 2 / 5 / MERGE_GROUPS_IN_FLIGHT / record_bytes;
        if sort_run_records == 0 || merge_group_records == 0 {
            return Err(Error::invalid_input(format!(
                "MinHash LSH sort memory budget of {memory_bytes} bytes (LANCE_MEM_POOL_SIZE) is too small"
            )));
        }
        Ok(Self {
            params,
            page_rows: DEFAULT_PAGE_ROWS,
            sort_run_records,
            merge_group_records,
            spill_limit_bytes: options.max_temp_directory_size(),
        })
    }

    pub fn params(&self) -> &MinHashLshIndexParams {
        &self.params
    }

    /// Rows per logical page of `bands.lance`; exposed so tests can force
    /// multi-page layouts with small inputs.
    pub fn with_page_rows(mut self, page_rows: usize) -> Result<Self> {
        if page_rows == 0 {
            return Err(Error::invalid_input(
                "MinHash LSH page_rows must be positive".to_string(),
            ));
        }
        self.page_rows = page_rows;
        Ok(self)
    }

    /// Records per in-memory sort run; exposed so tests can force spilling.
    pub fn with_sort_run_records(mut self, sort_run_records: usize) -> Result<Self> {
        if sort_run_records == 0 {
            return Err(Error::invalid_input(
                "MinHash LSH sort_run_records must be positive".to_string(),
            ));
        }
        self.sort_run_records = sort_run_records;
        Ok(self)
    }

    /// Records per merge group; exposed so tests can force streaming merges
    /// with small inputs.
    pub fn with_merge_group_records(mut self, merge_group_records: usize) -> Result<Self> {
        if merge_group_records == 0 {
            return Err(Error::invalid_input(
                "MinHash LSH merge_group_records must be positive".to_string(),
            ));
        }
        self.merge_group_records = merge_group_records;
        Ok(self)
    }

    /// Bound the temporary disk space of the build; a build that would
    /// exceed it fails before writing the spill that crosses the limit.
    pub fn with_spill_limit_bytes(mut self, bytes: u64) -> Self {
        self.spill_limit_bytes = bytes;
        self
    }

    /// Build the index files from a stream of `value` (text) and `_rowid`
    /// batches.
    pub async fn train(
        &self,
        data: SendableRecordBatchStream,
        store: &dyn IndexStore,
    ) -> Result<Vec<IndexFile>> {
        crate::resources::admission::check_unscoped_index_build("MinHash LSH train")?;
        self.train_with_progress(data, store, &NoopIndexBuildProgress)
            .await
    }

    /// [`Self::train`], reporting its stages to `progress`.
    pub(super) async fn train_with_progress(
        &self,
        data: SendableRecordBatchStream,
        store: &dyn IndexStore,
        progress: &dyn IndexBuildProgress,
    ) -> Result<Vec<IndexFile>> {
        let generator = SignatureGenerator::try_new(&self.params)?;
        self.train_signed(text_signed_batches(data, generator), store, progress)
            .await
    }

    /// Build the index files from the surviving rows of existing signature
    /// tables plus optional new text batches, without tokenizing the existing
    /// rows again. Used by segment merges, updates and row id remaps.
    pub(super) async fn rebuild_from(
        &self,
        sources: Vec<SignatureSource<'_>>,
        new_data: Option<SendableRecordBatchStream>,
        store: &dyn IndexStore,
    ) -> Result<Vec<IndexFile>> {
        let generator = SignatureGenerator::try_new(&self.params)?;
        let mut streams: Vec<SignedBatchStream<'_>> = sources
            .iter()
            .map(|source| source.signed_batches(generator.clone()))
            .collect();
        if let Some(new_data) = new_data {
            streams.push(Box::pin(text_signed_batches(new_data, generator)));
        }
        self.train_signed(
            futures::stream::iter(streams).flatten(),
            store,
            &NoopIndexBuildProgress,
        )
        .await
    }

    /// Write `signatures.lance` and `bands.lance` from signed batches,
    /// assigning doc ids in arrival order.
    async fn train_signed(
        &self,
        signed_batches: impl Stream<Item = Result<SignedBatch>> + Send,
        store: &dyn IndexStore,
        progress: &dyn IndexBuildProgress,
    ) -> Result<Vec<IndexFile>> {
        progress
            .stage_start("compute_signatures", None, "rows")
            .await?;
        let num_hashes = self.params.num_hashes as usize;
        let num_bands = self.params.num_bands as usize;
        let schema = signatures_schema(self.params.num_hashes as i32, true);
        let signature_write_rows = rows_per_batch(signature_row_bytes(num_hashes));
        let mut signatures_writer = store
            .new_index_file(SIGNATURES_FILENAME, schema.clone())
            .await?;

        // The signing stream (CPU-pool tasks behind `buffered`) only makes
        // progress while it is polled, and the consumer below also waits on
        // spills and on file writes. A driver keeps polling the stream into
        // a bounded queue and the signature file is written by its own task,
        // so neither wait idles the CPU pool.
        let (signed_tx, mut signed_rx) = tokio::sync::mpsc::channel(SIGNED_BATCH_QUEUE);
        let driver = async move {
            let mut signed_batches = std::pin::pin!(signed_batches);
            while let Some(signed) = signed_batches.next().await
                && signed_tx.send(signed).await.is_ok()
            {}
        };
        let (batch_tx, mut batch_rx) = tokio::sync::mpsc::channel::<RecordBatch>(4);
        let writer = lance_core::utils::tokio::spawn(async move {
            while let Some(batch) = batch_rx.recv().await {
                signatures_writer.write_record_batch(batch).await?;
            }
            Ok::<_, Error>(signatures_writer)
        });
        let schema = &schema;
        let consumer = async move {
            let mut sorter = RunSorter {
                run: Vec::new(),
                run_records: self.sort_run_records,
                spill_limit_bytes: self.spill_limit_bytes,
                partitions_per_band: SPILL_PARTITIONS / num_bands,
                // The maps live beside the runs while spilling and beside the
                // merge groups while merging: half the merge groups' share, a
                // fifth of the memory budget.
                partition_map_bytes: self.merge_group_records
                    * MERGE_GROUPS_IN_FLIGHT
                    * size_of::<(u64, u32)>()
                    / 2,
                shift: 0,
                spill_dir: None,
                spills: FuturesOrdered::new(),
                spilled: Vec::new(),
            };
            let mut num_docs: u64 = 0;
            // Signed batches are coalesced into larger write batches.
            let mut row_ids: Vec<u64> = Vec::new();
            let mut signatures: Vec<SignatureValue> = Vec::new();
            let send = |batch: RecordBatch| async {
                batch_tx.send(batch).await.map_err(|_| {
                    Error::internal("signature writer task stopped before the build finished")
                })
            };
            while let Some(signed) = signed_rx.recv().await {
                let signed = signed?;
                for keys in signed.band_keys.chunks_exact(num_bands) {
                    sorter.push(keys, checked_doc_id(num_docs)?).await?;
                    num_docs += 1;
                }
                row_ids.extend_from_slice(&signed.row_ids);
                signatures.extend_from_slice(&signed.signatures);
                if row_ids.len() >= signature_write_rows {
                    send(signatures_batch(
                        schema,
                        std::mem::take(&mut row_ids),
                        std::mem::take(&mut signatures),
                        num_hashes as i32,
                    )?)
                    .await?;
                }
            }
            if !row_ids.is_empty() {
                send(signatures_batch(
                    schema,
                    row_ids,
                    signatures,
                    num_hashes as i32,
                )?)
                .await?;
            }
            Ok::<_, Error>((sorter, num_docs))
        };
        let ((), consumed) = futures::join!(driver, consumer);
        // The writer's own error explains a consumer that failed to send.
        let mut signatures_writer = writer
            .await
            .map_err(|err| Error::internal(format!("signature writer task failed: {err}")))??;
        let (sorter, num_docs) = consumed?;

        let metadata = HashMap::from([
            (DETAILS_META_KEY.to_string(), self.params.details_hex()?),
            (
                INDEX_VERSION_META_KEY.to_string(),
                MINHASH_LSH_INDEX_VERSION.to_string(),
            ),
        ]);
        // A spill failure must not cancel publication of the signatures file:
        // the caller can reclaim the output directory once this build returns.
        let (signatures_file, runs) = futures::join!(
            signatures_writer.finish_with_metadata(metadata),
            sorter.finish()
        );
        let signatures_file = signatures_file?;
        let runs = runs?;
        progress.stage_complete("compute_signatures").await?;

        progress.stage_start("write_bands", None, "files").await?;
        let bands_file = self.write_bands(store, &runs, num_docs).await?;
        progress.stage_complete("write_bands").await?;
        Ok(vec![signatures_file, bands_file])
    }

    /// Write the sorted records to `bands.lance`; spilled runs are merged one
    /// key-range group at a time, several groups in flight as independent
    /// tasks, written in order.
    async fn write_bands(
        &self,
        store: &dyn IndexStore,
        runs: &SortedRuns,
        num_docs: u64,
    ) -> Result<IndexFile> {
        let mut bands = BandsWriter {
            writer: store
                .new_index_file(BANDS_FILENAME, BANDS_SCHEMA.clone())
                .await?,
            page_rows: self.page_rows,
            rows_written: 0,
            last_key: None,
            page_max_keys: Vec::new(),
        };
        match runs {
            SortedRuns::Resident(records) => {
                for chunk in records.chunks(rows_per_batch(BAND_ROW_BYTES)) {
                    let (keys, doc_ids) = chunk.iter().copied().unzip();
                    bands.write_batch(keys, doc_ids).await?;
                }
            }
            SortedRuns::Spilled(runs) => {
                // Each group is its own task so gathering and sorting proceed
                // while this loop waits on the writer. A group within the
                // budget arrives as one batch; a larger one is streamed in
                // batches through a channel that holds one at a time.
                let budget = self.merge_group_records;
                let mut merged =
                    futures::stream::iter(merge_groups(runs, self.merge_group_records))
                        .map(|group| {
                            let runs = runs.clone();
                            let (output, batches) = mpsc::channel(1);
                            let task = lance_core::utils::tokio::spawn(async move {
                                if group_records(&runs, &group) <= budget {
                                    let batch = merge_group(&runs, group).await;
                                    output.send(batch).await.map_err(|_| {
                                        Error::internal(
                                            "bands writer stopped before the merge finished",
                                        )
                                    })
                                } else {
                                    stream_merge_group(&runs, group, budget, output).await
                                }
                            });
                            futures::future::ready((batches, task))
                        })
                        .buffered(
                            (get_num_compute_intensive_cpus() / 4).clamp(1, MERGE_GROUPS_IN_FLIGHT),
                        );
                while let Some((mut batches, task)) = merged.next().await {
                    while let Some(batch) = batches.recv().await {
                        let (keys, doc_ids) = batch?;
                        if !keys.is_empty() {
                            bands.write_batch(keys, doc_ids).await?;
                        }
                    }
                    task.await
                        .map_err(|err| Error::internal(format!("merge task failed: {err}")))??;
                }
            }
        }
        bands.finish(&self.params, num_docs).await
    }
}
