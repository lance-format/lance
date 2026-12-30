// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Encoded narrow pages shared by one file's budgeted full scan.

use std::{
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

use bytes::Bytes;
use futures::{
    FutureExt, TryFutureExt,
    future::{BoxFuture, Shared},
};
use lance_core::{Error, Result, error::CloneableError, utils::io_stats::IoStatsRecorder};
use lance_encoding::EncodingsIo;
use lance_io::read_budget::{PageReservation, ReadMemoryBudget};

use super::{CachedProjectionPlan, ProjectedFileReader, ReaderProjection, fixed_width};
use crate::version::ConcreteFileVersion;
use crate::writer::PAGE_BUFFER_ALIGNMENT;

/// State shared only by the units of this open file, never by a cached plan.
#[derive(Debug)]
pub(super) struct UnitPages {
    budget: Arc<ReadMemoryBudget>,
    file_limit: u64,
    file_io: Arc<dyn EncodingsIo>,
    pages: OnceLock<Option<Arc<Pages>>>,
}

impl ProjectedFileReader {
    /// Share small encoded pages across subsequent range reads of one full scan.
    /// Call before cloning the reader for individual units.
    #[doc(hidden)]
    pub fn enable_unit_pages(&mut self, budget: Arc<ReadMemoryBudget>, max_iop_size: u64) {
        if !matches!(
            self.version(),
            ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
        ) {
            return;
        }
        // Leave room for other files. Keep even a fully coalesced fill below
        // the split thresholds so reassembly cannot pin both chunks and copies.
        // This intentionally uses the raw read_chunk_size option rather than the
        // whole-page effective chunk: admitted/budgeted reads manage their own
        // reservation and must not grow a unit fill past the caller's setting.
        let file_limit = (budget.unit_bytes() / 8)
            .min(max_iop_size)
            .min(self.core.options.read_chunk_size);
        self.unit_pages = Some(Arc::new(UnitPages {
            budget,
            file_limit,
            file_io: self.core.scheduler.clone(),
            pages: OnceLock::new(),
        }));
    }
}

type PageRead = Shared<BoxFuture<'static, std::result::Result<Arc<Vec<Bytes>>, CloneableError>>>;

#[derive(Debug)]
struct Pages {
    file_io: Arc<dyn EncodingsIo>,
    ranges: Vec<Range<u64>>,
    data: OnceLock<PageRead>,
    bytes: u64,
    charge: Mutex<Option<PageReservation>>,
}

impl UnitPages {
    pub(super) fn scheduler(
        &self,
        plan: &CachedProjectionPlan,
        unit_rows: u64,
        inner: &Arc<dyn EncodingsIo>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        let pages = self
            .pages
            .get_or_init(|| self.plan(plan, unit_rows))
            .as_ref()?;
        pages.try_charge(&self.budget)?;
        Some(Arc::new(PageIo {
            inner: inner.clone(),
            pages: pages.clone(),
        }))
    }

    fn plan(&self, plan: &CachedProjectionPlan, unit_rows: u64) -> Option<Arc<Pages>> {
        let ReaderProjection {
            schema,
            column_indices,
            ..
        } = &plan.prepared.decoder_projection;
        if plan.scheduler.is_none() || schema.fields.len() != column_indices.len() {
            return None;
        }
        // Both formats validate aligned buffer starts. A gap shorter than one
        // alignment can only be padding, charged here along with the data.
        let alignment = PAGE_BUFFER_ALIGNMENT as u64;
        let mut ranges = Vec::new();
        let mut bytes = 0u64;
        for (field, &index) in schema.fields.iter().zip(column_indices) {
            if !field.children.is_empty() || !is_narrow(&field.data_type()) {
                continue;
            }
            let Some(col) = plan.prepared.column_infos.get(index as usize) else {
                continue;
            };
            for page in col.page_infos.iter() {
                // The first unit is a sample. Skip pages too short for two
                // such reads, even if their encoded payload fits the budget.
                if page.num_rows / 2 < unit_rows {
                    continue;
                }
                let buffers = &page.buffer_offsets_and_sizes;
                let Some(total) = buffers.iter().try_fold(bytes, |sum, (_, size)| {
                    sum.checked_add(size.checked_next_multiple_of(alignment)?)
                }) else {
                    continue;
                };
                if total > self.file_limit {
                    continue;
                }
                for &(start, size) in buffers.iter().filter(|(_, size)| *size > 0) {
                    ranges.push(start..start.checked_add(size)?);
                }
                bytes = total;
            }
        }
        if ranges.is_empty() {
            return None;
        }
        ranges.sort_unstable_by_key(|r| r.start);
        let gap = self.file_io.coalesce_gap().min(alignment - 1);
        Some(Arc::new(Pages {
            file_io: self.file_io.with_coalesce_gap(gap)?,
            ranges,
            data: OnceLock::new(),
            bytes,
            charge: Mutex::new(None),
        }))
    }
}

// Bound the decoded width too: a highly compressible wide payload could
// otherwise look cheap. Allow fixed-size values up to Arrow's widest decimal.
fn is_narrow(data_type: &arrow_schema::DataType) -> bool {
    fixed_width(data_type).is_some_and(|width| width > 0.0 && width <= 32.0)
}

impl Pages {
    // A later file may first run while earlier units fill the read-ahead
    // allowance. Cache its plan, but let later units retry a declined charge.
    // Serialize the check and charge only, never I/O or a wait for capacity.
    fn try_charge(&self, budget: &Arc<ReadMemoryBudget>) -> Option<()> {
        let mut charge = self.charge.lock().ok()?;
        if charge.is_none() {
            *charge = Some(budget.try_reserve_pages(self.bytes)?);
        }
        Some(())
    }

    fn lookup(&self, range: &Range<u64>) -> Option<(usize, Range<usize>)> {
        let i = self
            .ranges
            .partition_point(|r| r.start <= range.start)
            .checked_sub(1)?;
        let page = &self.ranges[i];
        if range.is_empty() || range.end > page.end {
            return None;
        }
        Some((
            i,
            usize::try_from(range.start - page.start).ok()?
                ..usize::try_from(range.end - page.start).ok()?,
        ))
    }

    // Start on the first hit, alongside the wide reads. Any unit can drive the
    // shared future even if the partition that submitted it stops polling.
    fn read(&self, priority: u64) -> PageRead {
        self.data
            .get_or_init(|| {
                let count = self.ranges.len();
                self.file_io
                    .submit_request(self.ranges.clone(), priority)
                    .and_then(move |data| async move {
                        if data.len() != count {
                            return Err(Error::internal(format!(
                                "expected {count} page buffers, got {}",
                                data.len()
                            )));
                        }
                        // The reservation covers the backing reads including
                        // padding, so keep their slices without a second copy.
                        Ok(Arc::new(data))
                    })
                    .map_err(CloneableError::new)
                    .boxed()
                    .shared()
            })
            .clone()
    }
}

#[derive(Debug)]
struct PageIo {
    inner: Arc<dyn EncodingsIo>,
    pages: Arc<Pages>,
}

impl EncodingsIo for PageIo {
    fn has_payload_read_budget(&self) -> bool {
        self.inner.has_payload_read_budget()
    }

    fn supports_whole_page_reads(&self) -> bool {
        self.inner.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        self.inner.max_iop_size()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.inner.decode_reservation()
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(self.inner.with_decode_budget(bytes)?.map(|inner| {
            Arc::new(Self {
                inner,
                pages: self.pages.clone(),
            }) as Arc<dyn EncodingsIo>
        }))
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.inner.scoped_io_stats()
    }

    fn io_buffer_size(&self) -> Option<u64> {
        self.inner.io_buffer_size()
    }

    fn max_single_prefetch_size(&self) -> Option<u64> {
        self.inner.max_single_prefetch_size()
    }

    fn coalesce_gap(&self) -> u64 {
        self.inner.coalesce_gap()
    }

    fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn EncodingsIo>> {
        // Only opt in for the transient reads. Shared pages use file_io.
        Some(Arc::new(Self {
            inner: self.inner.with_cloud_burst_coalescing()?,
            pages: self.pages.clone(),
        }))
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_coalesce_gap(gap)?,
            pages: self.pages.clone(),
        }))
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_bypass_backpressure()?,
            pages: self.pages.clone(),
        }))
    }

    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_io_stats(stats)?,
            pages: self.pages.clone(),
        }))
    }

    fn with_request_planner(
        &self,
        planner: Arc<lance_core::utils::request_planner::RequestPlanner>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            inner: self.inner.with_request_planner(planner)?,
            pages: self.pages.clone(),
        }))
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        if !ranges
            .iter()
            .any(|range| self.pages.lookup(range).is_some())
        {
            return self.inner.submit_request(ranges, priority);
        }
        let mut misses = Vec::new();
        let hits = ranges
            .into_iter()
            .map(|range| {
                let hit = self.pages.lookup(&range);
                if hit.is_none() {
                    misses.push(range);
                }
                hit
            })
            .collect::<Vec<_>>();
        // The shared fetch uses the file's original recorder. Each admitted
        // unit owns only the slices it actually feeds to its decoder.
        if let Some(stats) = self.inner.scoped_io_stats() {
            stats.record_cached_bytes(hits.iter().flatten().map(|(_, r)| r.len() as u64).sum());
        }
        let pages = self
            .pages
            .read(priority)
            .map_err(CloneableError::into_inner);
        let pending = if misses.is_empty() {
            futures::future::ready(Ok(Vec::new())).boxed()
        } else {
            self.inner.submit_request(misses, priority)
        };
        let cache = self.pages.clone();
        async move {
            let (cached, fetched) = futures::try_join!(pages, pending)?;
            let mut fetched = fetched.into_iter();
            // Do not let an emitted array keep a cached buffer past its charge.
            let result = hits
                .into_iter()
                .map(|hit| {
                    match hit {
                        Some((i, range)) => cached[i].get(range).map(Bytes::copy_from_slice),
                        None => fetched.next(),
                    }
                    .ok_or_else(|| Error::internal("incomplete page read"))
                })
                .collect();
            drop(cache);
            result
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, TimeUnit};
    use lance_encoding::BufferScheduler;

    use super::*;

    #[rstest::rstest]
    #[case::bit(DataType::Boolean, true)]
    #[case::timestamp(DataType::Timestamp(TimeUnit::Nanosecond, None), true)]
    #[case::date(DataType::Date32, true)]
    #[case::uuid(DataType::FixedSizeBinary(16), true)]
    #[case::decimal(DataType::Decimal256(60, 0), true)]
    #[case::wide_binary(DataType::FixedSizeBinary(16_384), false)]
    #[case::variable_binary(DataType::LargeBinary, false)]
    #[case::text(DataType::Utf8, false)]
    fn only_narrow_fixed_width_values_are_eligible(#[case] ty: DataType, #[case] eligible: bool) {
        assert_eq!(is_narrow(&ty), eligible);
    }

    #[tokio::test]
    async fn unit_pages_preserve_order_and_release_charges() {
        let budget = Arc::new(ReadMemoryBudget::new(1024));
        let io = PageIo {
            inner: Arc::new(BufferScheduler::new(Bytes::from_static(b"0123456789"))),
            pages: Arc::new(Pages {
                file_io: Arc::new(BufferScheduler::new(Bytes::from_static(b"xxabcd"))),
                ranges: vec![2..6],
                data: OnceLock::new(),
                bytes: 4,
                charge: Mutex::new(None),
            }),
        };
        let occupied = budget.try_reserve_pages(64).unwrap();
        assert!(io.pages.try_charge(&budget).is_none());
        drop(occupied);
        io.pages.try_charge(&budget).unwrap();
        io.pages.try_charge(&budget).unwrap();
        assert_eq!(budget.reserved_bytes(), 4);
        let reads = io
            .submit_request(vec![3..5, 0..2, 2..6, 5..7, 6..6, 3..5], 0)
            .await
            .unwrap();
        assert_eq!(budget.reserved_bytes(), 4);
        let pending = io.submit_request(vec![2..4, 4..6], 1);
        drop(io);
        assert_eq!(budget.reserved_bytes(), 4);
        drop(pending);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(reads, ["bc", "01", "abcd", "56", "", "bc"]);
    }

    #[test]
    fn page_io_forwards_payload_and_decode_budget_capabilities() {
        #[derive(Debug)]
        struct ReservationIo(Arc<u64>);

        impl EncodingsIo for ReservationIo {
            fn has_payload_read_budget(&self) -> bool {
                true
            }

            fn supports_whole_page_reads(&self) -> bool {
                true
            }

            fn max_iop_size(&self) -> Option<u64> {
                Some(64 * 1024 * 1024)
            }

            fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
                Some(self.0.clone())
            }

            fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
                Ok(Some(Arc::new(Self(Arc::new(bytes)))))
            }

            fn submit_request(
                &self,
                _: Vec<Range<u64>>,
                _: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                unreachable!()
            }
        }

        let initial = Arc::new(7u64);
        let weak_initial = Arc::downgrade(&initial);
        let page_io: Arc<dyn EncodingsIo> = Arc::new(PageIo {
            inner: Arc::new(ReservationIo(initial)),
            pages: Arc::new(Pages {
                file_io: Arc::new(BufferScheduler::new(Bytes::from_static(b"xxabcd"))),
                ranges: vec![2..6],
                data: OnceLock::new(),
                bytes: 4,
                charge: Mutex::new(None),
            }),
        });
        assert!(page_io.has_payload_read_budget());
        assert!(page_io.supports_whole_page_reads());
        assert_eq!(page_io.max_iop_size(), Some(64 * 1024 * 1024));
        let held = page_io.decode_reservation().expect("decode reservation");
        let scoped = page_io
            .with_decode_budget(512)
            .unwrap()
            .expect("scoped page io");
        assert!(scoped.has_payload_read_budget());
        assert!(scoped.supports_whole_page_reads());
        assert_eq!(scoped.max_iop_size(), Some(64 * 1024 * 1024));
        assert!(scoped.decode_reservation().is_some());
        drop(page_io);
        assert!(weak_initial.upgrade().is_some());
        drop(held);
        assert!(weak_initial.upgrade().is_none());
    }
}
