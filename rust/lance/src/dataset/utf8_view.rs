// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Snapshot-bound random access to immutable UTF-8 data files.

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod prefetch;

use std::{
    collections::HashMap,
    fs::File,
    ops::Range,
    sync::{Arc, Mutex},
};

use arrow_array::{
    Array, BinaryViewArray, StringViewArray,
    builder::{ArrayBuilder, BinaryViewBuilder},
    cast::AsArray,
};
use arrow_schema::DataType;
use arrow_select::interleave::interleave;
use bytes::Bytes;
use lance_core::utils::{address::RowAddress, deletion::DeletionVector};
use lance_encoding::encodings::logical::primitive::{PlainFullZipFrame, PlainFullZipPage};
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use tokio::{sync::OnceCell, task::spawn_blocking};

use crate::{Dataset, Error, Result};

struct Page {
    start: u64,
    values: Option<PlainFullZipPage>,
}

struct MappedColumn {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    data: Bytes,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    source: prefetch::Source,
    pages: Vec<Page>,
    rows: u64,
    deleted: Option<Arc<DeletionVector>>,
}

enum Row<'a> {
    Deleted,
    Ordinary,
    Mapped(PlainFullZipFrame<'a>),
}

fn lookup(column: Option<&MappedColumn>, address: RowAddress) -> Result<Row<'_>> {
    let Some(column) = column else {
        return Ok(Row::Ordinary);
    };
    let offset = address.row_offset();
    let row = u64::from(offset);
    if row >= column.rows {
        return Err(Error::invalid_input(format!(
            "Row offset {row} out of bounds"
        )));
    }
    if column
        .deleted
        .as_ref()
        .is_some_and(|deleted| deleted.contains(offset))
    {
        return Ok(Row::Deleted);
    }
    let index = column.pages.partition_point(|p| p.start <= row) - 1;
    let page = &column.pages[index];
    Ok(match &page.values {
        Some(values) => Row::Mapped(values.frame((row - page.start) as usize)?),
        None => Row::Ordinary,
    })
}

/// Access pattern for best-effort local read-ahead. Hints do not alter the
/// returned values. Other stores, operating systems and layouts ignore them.
#[derive(Debug)]
pub enum ViewPrefetch {
    /// Do not issue read-ahead hints.
    Disabled,
    /// Only fetch the frame headers and bytes required by Arrow views.
    Headers,
    /// Expect the consumer to read each selected value in full.
    Full,
    /// One payload-relative byte range per input address, including duplicates
    /// and deleted addresses. Empty ranges request headers only. Hints are
    /// clipped to their frames and never replace bounds checks by consumers.
    Ranges(Vec<Range<usize>>),
}

struct Selection {
    mapped: BinaryViewArray,
    // Number of preceding live mapped rows and physical address. Deleted
    // fallback rows are identified after the batched take if needed.
    fallback: Vec<(usize, u64)>,
}

type Columns = HashMap<u32, Option<Arc<MappedColumn>>>;

struct Output {
    builder: BinaryViewBuilder,
    fallback: Vec<(usize, u64)>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn prefetch_batch(
    columns: &Columns,
    rows: &mut impl Iterator<Item = (usize, u64)>,
    prefetch: &ViewPrefetch,
    budget: &mut prefetch::Budget,
    output: &mut Output,
) -> Result<()> {
    // Limit temporary storage, even if all rows are tiny or duplicates.
    const ROW_WINDOW: usize = 4096;
    let mut pending = Vec::with_capacity(rows.size_hint().0.min(ROW_WINDOW));
    let mut plans = HashMap::new();
    for (i, raw) in rows.take(ROW_WINDOW) {
        let address = RowAddress::from(raw);
        let id = address.fragment_id();
        let (column, plan) = plans
            .entry(id)
            .or_insert_with(|| (columns[&id].as_deref(), prefetch::Plan::default()));
        match lookup(*column, address)? {
            Row::Deleted => continue,
            Row::Ordinary => output
                .fallback
                .push((output.builder.len() + pending.len(), raw)),
            Row::Mapped(frame) => {
                let span = match prefetch {
                    ViewPrefetch::Disabled | ViewPrefetch::Headers => Some(&(0..0)),
                    ViewPrefetch::Full => None,
                    ViewPrefetch::Ranges(ranges) => Some(&ranges[i]),
                };
                for range in frame.prefetch_ranges(span) {
                    plan.add(range, budget);
                }
                pending.push(frame);
                if !budget.available() {
                    break;
                }
            }
        }
    }
    for (column, plan) in plans.into_values() {
        if let Some(column) = column {
            plan.submit(&column.data, &column.source);
        }
    }
    for frame in pending {
        frame.append_bytes(&mut output.builder)?;
    }
    Ok(())
}

fn mapped_take(columns: &Columns, addresses: &[u64], prefetch: &ViewPrefetch) -> Result<Selection> {
    let mut output = Output {
        builder: BinaryViewBuilder::with_capacity(addresses.len()),
        fallback: Vec::new(),
    };
    let mut rows = addresses.iter().copied().enumerate();
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if !matches!(prefetch, ViewPrefetch::Disabled) {
        let mut budget = prefetch::Budget::default();
        while rows.len() != 0 && budget.available() {
            prefetch_batch(columns, &mut rows, prefetch, &mut budget, &mut output)?;
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let _ = prefetch;

    // Disabled, unsupported, or past the speculative I/O budget.
    for (_, raw) in rows.by_ref() {
        let address = RowAddress::from(raw);
        match lookup(columns[&address.fragment_id()].as_deref(), address)? {
            Row::Deleted => continue,
            Row::Ordinary => output.fallback.push((output.builder.len(), raw)),
            Row::Mapped(frame) => frame.append_bytes(&mut output.builder)?,
        }
    }
    Ok(Selection {
        mapped: output.builder.finish(),
        fallback: output.fallback,
    })
}

type FragmentSlot = Arc<OnceCell<Option<Arc<MappedColumn>>>>;

/// Read a top-level UTF-8 column by physical row address. A reader pins one
/// dataset snapshot and lazily maps each eligible local fragment once.
/// Reuse it across queries. Open another reader for a new snapshot.
///
/// To request plain FullZip pages set the Arrow field metadata
/// `lance-encoding:compression` to `none` and
/// `lance-encoding:structural-encoding` to `fullzip` before writing.
/// Other stores and layouts use ordinary Lance takes. Returned arrays own
/// their backing buffers independently of this reader.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use lance::{Dataset, dataset::Utf8ViewReader};
/// # use arrow_array::{Array, cast::AsArray, types::UInt64Type};
/// # async fn read(ds: Arc<Dataset>) -> lance::Result<()> {
/// // SAFETY: this application never modifies published data files in place.
/// let reader = unsafe { Utf8ViewReader::try_new(ds.clone(), "text")? };
/// let batch = ds.scan().empty_project()?.with_row_address()
///     .filter("id = 42")?.try_into_batch().await?;
/// let addresses = batch.column_by_name("_rowaddr").unwrap().as_primitive::<UInt64Type>();
/// let text = reader.take(addresses.values()).await?;
/// # Ok(())
/// # }
/// ```
pub struct Utf8ViewReader {
    dataset: Arc<Dataset>,
    field_id: i32,
    fragments: Mutex<HashMap<u32, FragmentSlot>>,
}

impl Utf8ViewReader {
    /// Bind the reader to a snapshot. See [`Utf8ViewReader`] for an example.
    ///
    /// # Safety
    ///
    /// The caller must ensure published local data files are never modified
    /// or truncated in place. Mappings can outlive the reader through returned
    /// Arrow buffers and through blocking reads that continue after a take
    /// future is cancelled. Normal Lance appends and compactions write new
    /// files. Unlinking an old file without modifying its contents is fine.
    pub unsafe fn try_new(dataset: Arc<Dataset>, column: &str) -> Result<Self> {
        let field = dataset
            .schema()
            .fields
            .iter()
            .find(|field| field.name == column)
            .filter(|field| field.data_type() == DataType::Utf8 && !field.is_blob())
            .ok_or_else(|| {
                Error::invalid_input(format!("Expected a top-level Utf8 column: {column}"))
            })?;
        Ok(Self {
            field_id: field.id,
            dataset,
            fragments: Mutex::default(),
        })
    }

    async fn open(&self, id: u32) -> Result<Option<Arc<MappedColumn>>> {
        let Some(fragment) = self.dataset.get_fragment(id as usize) else {
            return Ok(None);
        };
        let Some(file) = fragment.data_file_for_field(self.field_id as u32) else {
            return Ok(None);
        };
        if !fragment.metadata().overlays.is_empty()
            || !matches!(
                file.file_version()?,
                ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2
            )
        {
            return Ok(None);
        }
        let Some(column) = file
            .fields
            .iter()
            .zip(file.column_indices.iter())
            .find_map(|(&field, &column)| (field == self.field_id).then_some(column))
            .and_then(|i| usize::try_from(i).ok())
        else {
            return Ok(None);
        };
        let (store, path) = self.dataset.resolve_data_file_location(file).await?;
        if !store.has_direct_local_paths() {
            return Ok(None);
        }
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let input = scheduler.open_file(&path, &file.file_size_bytes).await?;
        let meta = fragment.get_file_metadata(&input).await?;
        let Some(info) = meta.column_infos.get(column) else {
            return Ok(None);
        };
        let pages = info.page_infos.clone();
        let size = meta.file_size();
        let rows = meta.num_rows;
        let deleted = fragment.get_deletion_vector().await?;
        let path = lance_io::local::path_to_filesystem(&path)?;
        spawn_blocking(move || {
            // Mapping may be unavailable even on a local filesystem. Keep
            // normal reads working if the OS refuses the mapping.
            let file = File::open(&path)?;
            // SAFETY: try_new requires immutable files for the lifetime of
            // all views. Bytes::from_owner transfers that lifetime to Arrow.
            let Ok(mapping) = (unsafe { memmap2::Mmap::map(&file) }) else {
                return Ok(None);
            };
            if mapping.len() as u64 != size {
                return Err(Error::corrupt_file_named(
                    "mapped data file",
                    "file size changed",
                ));
            }
            let data = Bytes::from_owner(mapping);
            let mut start = 0u64;
            let mut mapped = Vec::with_capacity(pages.len());
            for page in pages.iter() {
                if page.priority != start || page.num_rows > rows - start {
                    return Ok(None);
                }
                mapped.push(Page {
                    start,
                    values: PlainFullZipPage::try_new(page, &data)?,
                });
                start += page.num_rows;
            }
            if start != rows || mapped.iter().all(|p| p.values.is_none()) {
                return Ok(None);
            }
            Ok(Some(Arc::new(MappedColumn {
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                data,
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                source: prefetch::Source::new(path, &file),
                pages: mapped,
                rows,
                deleted,
            })))
        })
        .await?
    }

    async fn ordinary_take(&self, addresses: &[u64]) -> Result<BinaryViewArray> {
        let projection = self
            .dataset
            .schema()
            .project_by_ids(&[self.field_id], false);
        let batch = self
            .dataset
            .take_by_addresses_builder(addresses, projection)?
            .execute()
            .await?;
        Ok(StringViewArray::from(batch.column(0).as_string::<i32>()).to_binary_view())
    }

    /// Take `_rowaddr` values from this snapshot in request order, retaining
    /// duplicates and omitting deleted rows. See [`Utf8ViewReader`].
    /// Stable row IDs and addresses from other versions are not valid input.
    /// Requests full-value read-ahead and validates complete strings. Use [`Self::take_bytes`] for partial reads.
    pub async fn take(&self, addresses: &[u64]) -> Result<StringViewArray> {
        let bytes = self
            .take_bytes_with_prefetch(addresses, ViewPrefetch::Full)
            .await?;
        // Validation can fault in the entire payload of a mapped file.
        spawn_blocking(move || {
            bytes
                .to_string_view()
                .map_err(|err| Error::corrupt_file_named("UTF-8 view", err.to_string()))
        })
        .await?
    }

    /// Take the same rows as [`Self::take`] as raw bytes. On mapped pages this
    /// requests header-only read-ahead and reads the frame header and Arrow's inline bytes or four-byte prefix,
    /// without validating the entire string. Other layouts still use normal
    /// decoding. Check nulls, bounds and UTF-8 at the point of use.
    ///
    /// ```no_run
    /// # use arrow_array::Array;
    /// # use lance::dataset::Utf8ViewReader;
    /// # async fn read(reader: &Utf8ViewReader, addresses: &[u64]) -> Result<(), Box<dyn std::error::Error>> {
    /// let bytes = reader.take_bytes(addresses).await?;
    /// for value in bytes.iter().flatten() {
    ///     if let Some(span) = value.get(100..300) {
    ///         let text = std::str::from_utf8(span)?;
    ///         println!("{text}");
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take_bytes(&self, addresses: &[u64]) -> Result<BinaryViewArray> {
        self.take_bytes_with_prefetch(addresses, ViewPrefetch::Headers)
            .await
    }

    /// Like [`Self::take_bytes`], with an explicit access pattern. On Linux
    /// and macOS the reader samples resident pages and issues bounded hints
    /// for cold selections. A failed hint never prevents the ordinary read.
    ///
    /// ```no_run
    /// # use lance::dataset::{Utf8ViewReader, ViewPrefetch};
    /// # async fn read(reader: &Utf8ViewReader, addresses: &[u64]) -> lance::Result<()> {
    /// // For a byte search over the complete candidate texts:
    /// let files = reader.take_bytes_with_prefetch(addresses, ViewPrefetch::Full).await?;
    /// // For an excerpt at a known byte offset in each text:
    /// let spans = ViewPrefetch::Ranges(vec![100..300; addresses.len()]);
    /// let files = reader.take_bytes_with_prefetch(addresses, spans).await?;
    /// for bytes in files.iter().flatten() {
    ///     if let Some(excerpt) = bytes.get(100..300) {
    ///         // Check UTF-8 boundaries before using the excerpt as text.
    ///         let text = std::str::from_utf8(excerpt);
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn take_bytes_with_prefetch(
        &self,
        addresses: &[u64],
        prefetch: ViewPrefetch,
    ) -> Result<BinaryViewArray> {
        if let ViewPrefetch::Ranges(ranges) = &prefetch
            && ranges.len() != addresses.len()
        {
            return Err(Error::invalid_input(format!(
                "Expected one prefetch range per address, got {} ranges for {} addresses",
                ranges.len(),
                addresses.len()
            )));
        }
        let mut columns = HashMap::new();
        for &address in addresses {
            let id = RowAddress::from(address).fragment_id();
            if let std::collections::hash_map::Entry::Vacant(slot) = columns.entry(id) {
                let cell = self
                    .fragments
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entry(id)
                    .or_default()
                    .clone();
                slot.insert(cell.get_or_try_init(|| self.open(id)).await?.clone());
            }
        }
        if columns.values().all(Option::is_none) {
            return self.ordinary_take(addresses).await;
        }
        // Touching mapped bytes can fault on disk. Dispatch once per batch,
        // even for alternating fragments, and keep page faults off the CPU pool.
        let rows = addresses.to_vec();
        let Selection { mapped, fallback } =
            spawn_blocking(move || mapped_take(&columns, &rows, &prefetch)).await??;
        if fallback.is_empty() {
            return Ok(mapped);
        }

        // Decode each fallback row once, even when requests alternate between
        // mapped and ordinary fragments. A physical take omits deleted rows
        // without reporting their positions, so recover live addresses only
        // when the result is shorter than the unique request.
        let mut unique: Vec<_> = fallback.iter().map(|&(_, addr)| addr).collect();
        unique.sort_unstable();
        unique.dedup();
        let ordinary = self.ordinary_take(&unique).await?;
        if ordinary.len() != unique.len() {
            unique = self.dataset.filter_deleted_addresses(&unique).await?;
            if ordinary.len() != unique.len() {
                return Err(Error::internal(format!(
                    "UTF-8 take returned {} rows for {} live addresses",
                    ordinary.len(),
                    unique.len()
                )));
            }
        }
        let mut order = Vec::with_capacity(addresses.len());
        let mut next = 0;
        for (before, addr) in fallback {
            order.extend((next..before).map(|i| (0, i)));
            next = before;
            if let Ok(index) = unique.binary_search(&addr) {
                order.push((1, index));
            }
        }
        order.extend((next..mapped.len()).map(|i| (0, i)));
        // Arrow interleaves view descriptors while retaining both sets of buffers.
        Ok(interleave(&[&mapped, &ordinary], &order)?
            .as_binary_view()
            .clone())
    }
}
