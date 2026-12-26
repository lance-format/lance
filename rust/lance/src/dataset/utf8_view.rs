// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Snapshot-bound random access to immutable UTF-8 data files.

use std::{
    collections::HashMap,
    fs::File,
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
use lance_encoding::encodings::logical::primitive::PlainFullZipPage;
use lance_file::version::ConcreteFileVersion;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use tokio::{sync::OnceCell, task::spawn_blocking};

use crate::{Dataset, Error, Result};

struct Page {
    start: u64,
    values: Option<PlainFullZipPage>,
}

struct MappedColumn {
    pages: Vec<Page>,
    rows: u64,
    deleted: Option<Arc<DeletionVector>>,
}

impl MappedColumn {
    /// Return false only for pages that need the ordinary decoder.
    fn append(&self, offset: u32, builder: &mut BinaryViewBuilder) -> Result<bool> {
        let row = u64::from(offset);
        if row >= self.rows {
            return Err(Error::invalid_input(format!(
                "Row offset {row} out of bounds"
            )));
        }
        if self
            .deleted
            .as_ref()
            .is_some_and(|deleted| deleted.contains(offset))
        {
            return Ok(true);
        }
        let index = self.pages.partition_point(|p| p.start <= row) - 1;
        let page = &self.pages[index];
        let Some(values) = &page.values else {
            return Ok(false);
        };
        values.append_bytes((row - page.start) as usize, builder)?;
        Ok(true)
    }
}

struct Selection {
    mapped: BinaryViewArray,
    // Number of preceding live mapped rows and physical address. Deleted
    // fallback rows are identified after the batched take if needed.
    fallback: Vec<(usize, u64)>,
}

fn mapped_take(
    columns: &HashMap<u32, Option<Arc<MappedColumn>>>,
    addresses: &[u64],
) -> Result<Selection> {
    let mut fallback = Vec::new();
    let mut builder = BinaryViewBuilder::with_capacity(addresses.len());
    for &raw in addresses {
        let address = RowAddress::from(raw);
        if let Some(column) = &columns[&address.fragment_id()]
            && column.append(address.row_offset(), &mut builder)?
        {
            continue;
        }
        fallback.push((builder.len(), raw));
    }
    Ok(Selection {
        mapped: builder.finish(),
        fallback,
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
            let file = File::open(path)?;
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
    /// Validates complete strings. Use [`Self::take_bytes`] for partial reads.
    pub async fn take(&self, addresses: &[u64]) -> Result<StringViewArray> {
        let bytes = self.take_bytes(addresses).await?;
        // Validation can fault in the entire payload of a mapped file.
        spawn_blocking(move || {
            bytes
                .to_string_view()
                .map_err(|err| Error::corrupt_file_named("UTF-8 view", err.to_string()))
        })
        .await?
    }

    /// Take the same rows as [`Self::take`] as raw bytes. On mapped pages this
    /// reads the frame header and Arrow's inline bytes or four-byte prefix,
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
            spawn_blocking(move || mapped_take(&columns, &rows)).await??;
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
