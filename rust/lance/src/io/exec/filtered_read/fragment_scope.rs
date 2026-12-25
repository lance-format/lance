// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fragment selection and read coalescing for filtered scans.

use std::collections::hash_map::Entry;

use arrow_buffer::BooleanBufferBuilder;

use super::*;

/// Small deletion-free selections can use the existing vector coalescing
/// path. Bound the number of offsets converted eagerly across the scan.
const MAX_EAGER_PHYSICAL_OFFSETS: u64 = 64 * 1024;

impl FilteredReadStream {
    /// Handles are constructed here, I/O-free, only for the fragments the
    /// plan selects; priority is the fragment's position in the candidate
    /// list so a sparse plan keeps the original I/O order. Each distinct
    /// filter is planned once here and shared by the fragments that use it;
    /// fails if a filter cannot be planned.
    pub(super) fn plan_to_scoped_fragments(
        plan: &FilteredReadInternalPlan,
        fragments: &[Fragment],
        dataset: &Arc<Dataset>,
        options: &FilteredReadOptions,
        scan_scheduler: Arc<ScanScheduler>,
        base_schedulers: BaseSchedulers,
        materialize_blob_v2_binary: bool,
    ) -> Result<Vec<ScopedFragmentRead>> {
        let default_batch_size = options.batch_size.unwrap_or_else(|| {
            get_default_batch_size().unwrap_or_else(|| {
                std::cmp::max(
                    dataset.table_state.storage.as_ref().block_size() / 4,
                    BATCH_SIZE_FALLBACK,
                )
            }) as u32
        });
        let projection = Arc::new(options.projection.clone());
        let block_bytes = dataset.table_state.storage.block_size();
        let vector_row_bytes = options.vector_row_bytes();
        let mut scoped_fragments = Vec::new();
        // Preserve vector read coalescing for small manifests with no deletes.
        // The bound is shared by the plan, including across fragments.
        let mut remaining_eager_offsets = MAX_EAGER_PHYSICAL_OFFSETS;
        let table = Arc::new(dataset.table_view().to_table());
        // Read projection and physical filter for each distinct filter, keyed by
        // `Arc` identity since fragments share their filter's `Arc`
        let mut planned_filters: HashMap<*const Expr, (Arc<Projection>, Arc<dyn PhysicalExpr>)> =
            HashMap::new();
        // Keyed by `Arc` identity like `planned_filters`; `projection` and
        // `planned_filters` keep every key alive for the loop
        let mut read_schemas: HashMap<*const Projection, Arc<FragmentReadSchemas>> = HashMap::new();
        let output_schema = scan_output_schema(&options.projection, materialize_blob_v2_binary);

        for (priority, fragment) in fragments.iter().enumerate() {
            let fragment_id = fragment.id as u32;

            // Check if this fragment is in the plan
            let ranges = plan
                .rows
                .get(&fragment_id)
                .filter(|ranges| !ranges.is_empty());
            let selection = plan.physical_selection.as_ref().filter(|selection| {
                selection.get(&fragment_id).is_some_and(|rows| match rows {
                    RowAddrSelection::Full => true,
                    RowAddrSelection::Partial(bitmap) => !bitmap.is_empty(),
                })
            });
            if plan.all_live_rows || ranges.is_some() || selection.is_some() {
                let (read_projection, physical_filter) = match plan.filters.get(&fragment_id) {
                    None => (projection.clone(), None),
                    Some(filter) => {
                        let (read_projection, physical_filter) =
                            match planned_filters.entry(Arc::as_ptr(filter)) {
                                Entry::Occupied(planned) => planned.into_mut(),
                                Entry::Vacant(entry) => {
                                    let (read_projection, physical_filter) =
                                        options.plan_filter(filter)?;
                                    entry.insert((Arc::new(read_projection), physical_filter))
                                }
                            };
                        (read_projection.clone(), Some(physical_filter.clone()))
                    }
                };

                let mut ranges = ranges.cloned().unwrap_or_default();
                // A full imported fragment with no deletions already has a
                // single contiguous range. Keep dense reads on their usual path.
                let selection = selection.filter(|selection| {
                    if fragment.deletion_file.is_some() {
                        return true;
                    }
                    match (selection.get(&fragment_id), fragment.physical_rows) {
                        (Some(RowAddrSelection::Full), Some(rows)) => {
                            ranges.push(0..rows as u64);
                            false
                        }
                        (Some(RowAddrSelection::Partial(bitmap)), _)
                            if bitmap.len() <= remaining_eager_offsets =>
                        {
                            remaining_eager_offsets -= bitmap.len();
                            ranges = bitmap_to_ranges(bitmap);
                            false
                        }
                        _ => true,
                    }
                });
                // A full predicate with no per-fragment recheck means the
                // planned offsets already satisfy it. Uncovered fragments
                // still evaluate the full predicate on their ordinary read.
                let selected_offsets = if physical_filter.is_none() && ranges.len() > 1 {
                    vector_row_bytes.and_then(|row_bytes| {
                        Self::coalesce_vector_ranges(
                            &mut ranges,
                            (block_bytes / row_bytes) as u64,
                            (64 * 1024 / row_bytes) as u64,
                            fragment.physical_rows,
                        )
                    })
                } else {
                    None
                };

                let schemas = read_schemas
                    .entry(Arc::as_ptr(&read_projection))
                    .or_insert_with(|| {
                        Arc::new(FragmentReadSchemas::new(
                            dataset,
                            &read_projection,
                            output_schema.clone(),
                            materialize_blob_v2_binary,
                        ))
                    })
                    .clone();

                // Coalescing can widen the physical ranges across deleted rows.
                let ignore_deletions = plan.ranges_exclude_deletions && selected_offsets.is_none();
                scoped_fragments.push(ScopedFragmentRead {
                    fragment: Arc::new(FileFragment::from_table(
                        dataset.clone(),
                        table.clone(),
                        fragment.clone(),
                    )),
                    ranges,
                    all_live_rows: plan.all_live_rows,
                    physical_selection: selection.cloned(),
                    selected_offsets,
                    read_projection,
                    schemas,
                    with_deleted_rows: options.with_deleted_rows,
                    ignore_deletions,
                    fragment_id_column: options.fragment_id_column.clone(),
                    batch_size: default_batch_size,
                    file_reader_options: options.file_reader_options.clone(),
                    physical_filter,
                    priority: priority as u32,
                    scan_scheduler: scan_scheduler.clone(),
                    base_schedulers: base_schedulers.clone(),
                });
            }
        }

        Ok(scoped_fragments)
    }

    /// Merge nearby ranges, or stream across the hits when every sequential
    /// read window in this fragment contains a hit. The selection is exact
    /// even when the physical read spans gaps or deleted offsets.
    pub(super) fn coalesce_vector_ranges(
        ranges: &mut Vec<Range<u64>>,
        block_rows: u64,
        sequential_window_rows: u64,
        physical_rows: Option<usize>,
    ) -> Option<Arc<RoaringBitmap>> {
        if block_rows == 0 {
            return None;
        }
        ranges.retain(|range| !range.is_empty());
        ranges.sort_unstable_by_key(|range| range.start);
        // A dispersed selection can put a small read in every 64 KiB of vector
        // data. At that point streaming between the outer hits avoids a request
        // per run. Fragments with untouched windows keep their sparse reads.
        let stream = sequential_window_rows > block_rows
            && physical_rows.is_some_and(|rows| {
                ranges
                    .first()
                    .is_some_and(|first| first.start < sequential_window_rows)
                    && ranges.last().is_some_and(|last| {
                        last.end.div_ceil(sequential_window_rows)
                            == (rows as u64).div_ceil(sequential_window_rows)
                    })
                    && ranges.windows(2).all(|w| {
                        w[1].start / sequential_window_rows
                            <= (w[0].end - 1) / sequential_window_rows + 1
                    })
            });
        let close =
            |end: u64, start: u64| stream || start / block_rows <= (end - 1) / block_rows + 2;
        if !ranges.windows(2).any(|w| close(w[0].end, w[1].start)) {
            return None;
        }
        let mut selected = RoaringBitmap::new();
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for range in ranges.drain(..) {
            // Inclusive upper bound also admits the last u32 physical offset.
            selected.insert_range(range.start as u32..=(range.end - 1) as u32);
            if let Some(last) = merged.last_mut()
                && close(last.end, range.start)
            {
                last.end = last.end.max(range.end);
            } else {
                merged.push(range);
            }
        }
        *ranges = merged;
        Some(Arc::new(selected))
    }

    /// Enumerate matching offsets directly in a contiguous physical batch.
    pub(super) fn vector_offset_mask(
        addresses: &arrow_array::UInt64Array,
        selected: &RoaringBitmap,
    ) -> BooleanArray {
        let values = addresses.values();
        if let (Some(&first), Some(&last)) = (values.first(), values.last())
            && addresses.null_count() == 0
            && first >> 32 == last >> 32
            && last.checked_sub(first) == Some((values.len() - 1) as u64)
            && values.windows(2).all(|w| w[0].checked_add(1) == Some(w[1]))
        {
            let mut mask = BooleanBufferBuilder::new(values.len());
            mask.append_n(values.len(), false);
            for offset in selected.range(first as u32..=last as u32) {
                mask.set_bit((offset - first as u32) as usize, true);
            }
            return BooleanArray::new(mask.finish(), None);
        }
        BooleanArray::from_iter(
            addresses
                .iter()
                .map(|addr| addr.map(|a| selected.contains(a as u32))),
        )
    }
}
