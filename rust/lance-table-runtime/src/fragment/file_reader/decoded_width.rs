// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::DataType;
use itertools::Itertools;
use lance_core::cache::{CacheKey, LanceCache};
use lance_core::datatypes::{Field, FieldId, Schema};
use lance_core::deepsize::DeepSizeOf;
use lance_io::ReadBatchParams;

use crate::fragment::FileFragment;
use crate::read_budget::{DecodedColumnWidths, WidthProjection};

impl FileFragment {
    /// Collect resident full-file measurements without resolving new stores or opening files.
    ///
    /// ```
    /// # use lance_table_runtime::FileFragment;
    /// # use lance_core::datatypes::Schema;
    /// # fn example(fragment: &FileFragment, projection: &Schema) {
    /// let widths = fragment.cached_decoded_column_widths(projection);
    /// # }
    /// ```
    pub fn cached_decoded_column_widths(&self, projection: &Schema) -> DecodedColumnWidths {
        let mut widths = DecodedColumnWidths::default();
        let context = self.read_context();
        let storage = context.storage();
        let bases = context.base_paths();
        let keys: Vec<_> = projection
            .fields
            .iter()
            .filter(|field| may_need_width(field))
            .map(|field| ColumnWidthKey(WidthProjection::new(field)))
            .collect();
        // Structural files can map only the leaves of a struct. Any mapped
        // child identifies a candidate, but only the exact projection can hit.
        let fields: HashMap<_, _> = keys
            .iter()
            .flat_map(|key| key.0.field_ids.iter().map(move |id| (*id, key)))
            .collect();
        for file in &self.metadata.files {
            let mut projected = file
                .fields
                .iter()
                .filter_map(|id| fields.get(id).copied())
                .unique_by(|key| key.0.field_ids[0])
                .peekable();
            if projected.peek().is_none() {
                continue;
            }
            let Some(store) = storage.resolved_storage(file.base_id, bases) else {
                continue;
            };
            let Ok(directory) = storage.data_file_dir_for_base(file.base_id, bases) else {
                continue;
            };
            let cache = storage
                .metadata_cache
                .data_file_metadata_cache(&store.store_prefix, &file.path_in(directory, &store));
            for key in projected {
                if let Some(width) = cache.try_get_immediate_with_key(key) {
                    widths.insert_projection(key.0.clone(), width.0);
                }
            }
        }
        widths
    }
}

#[derive(Debug)]
struct ColumnWidthKey(WidthProjection);

#[derive(Debug, DeepSizeOf)]
struct ColumnWidth(f64);

impl CacheKey for ColumnWidthKey {
    type ValueType = ColumnWidth;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "decoded-width/{:?}/{:?}",
            self.0.field_ids, self.0.layout
        ))
    }

    fn type_name() -> &'static str {
        "FileColumnDecodedWidth"
    }
}

/// Whether page metadata can leave the decoded width of this field unknown.
/// Blob descriptors use a separate physical projection and payload accounting.
fn may_need_width(field: &Field) -> bool {
    if field.is_blob() {
        return false;
    }
    match field.data_type() {
        DataType::Boolean | DataType::FixedSizeBinary(_) => false,
        DataType::Struct(_) | DataType::FixedSizeList(_, _) => {
            field.is_packed_struct() || field.children.iter().any(may_need_width)
        }
        data_type => data_type.primitive_width().is_none(),
    }
}

/// One open file reader's observation, shared by its budgeted units. The
/// file-scoped metadata cache receives only widths backed by complete physical
/// coverage. Ordered field IDs distinguish physical projections that expose
/// the same Arrow shape after a schema rename.
#[derive(Debug)]
pub(super) struct FileWidths {
    cache: LanceCache,
    file_rows: u64,
    columns: Vec<(usize, ColumnWidthKey)>,
    pending: Mutex<Option<Observation>>,
}

#[derive(Debug, Default)]
struct Observation {
    covered: BTreeMap<u64, u64>,
    rows: u64,
    bytes: Vec<u64>,
}

impl Observation {
    /// Count a completed batch once, merging adjacent coverage. Overlapping
    /// batches cannot safely contribute a partial byte count for their arrays.
    fn mark(&mut self, range: Range<u64>) -> bool {
        let before = self
            .covered
            .range(..=range.start)
            .next_back()
            .map(|(&start, &end)| (start, end));
        let after = self
            .covered
            .range(range.start..)
            .next()
            .map(|(&start, &end)| (start, end));
        if before.is_some_and(|(_, end)| end > range.start)
            || after.is_some_and(|(start, _)| start < range.end)
        {
            return false;
        }
        let mut start = range.start;
        let mut end = range.end;
        if let Some((before_start, before_end)) = before
            && before_end == start
        {
            self.covered.remove(&before_start);
            start = before_start;
        }
        if let Some((after_start, after_end)) = after
            && end == after_start
        {
            self.covered.remove(&after_start);
            end = after_end;
        }
        self.covered.insert(start, end);
        self.rows += range.end - range.start;
        true
    }
}

impl FileWidths {
    pub(super) fn new(cache: LanceCache, file_rows: u64, schema: &Schema) -> Option<Self> {
        if file_rows == 0 || cache.capacity_bytes() == Some(0) {
            return None;
        }
        let columns: Vec<_> = schema
            .fields
            .iter()
            .enumerate()
            .filter(|(_, field)| may_need_width(field))
            .map(|(index, field)| (index, ColumnWidthKey(WidthProjection::new(field))))
            .collect();
        if columns.is_empty() {
            return None;
        }
        let bytes = vec![0; columns.len()];
        Some(Self {
            cache,
            file_rows,
            columns,
            pending: Mutex::new(Some(Observation {
                bytes,
                ..Default::default()
            })),
        })
    }

    /// A contiguous range can be measured before deletion handling or overlays.
    /// Disjoint selections and indexed takes do not contribute observations.
    pub(super) fn contiguous_range(
        &self,
        params: &ReadBatchParams,
        observe_units: bool,
    ) -> Option<Range<u64>> {
        if self.pending.lock().unwrap().is_none() {
            return None;
        }
        let range = match params {
            ReadBatchParams::RangeFull => 0..self.file_rows,
            ReadBatchParams::Range(range) => range.start as u64..range.end as u64,
            ReadBatchParams::RangeFrom(range) => range.start as u64..self.file_rows,
            ReadBatchParams::RangeTo(range) => 0..range.end as u64,
            ReadBatchParams::Ranges(ranges) => {
                if ranges.windows(2).any(|pair| pair[0].end != pair[1].start) {
                    return None;
                }
                ranges.first()?.start..ranges.last()?.end
            }
            ReadBatchParams::Indices(_) => return None,
        };
        if !observe_units && range != (0..self.file_rows) {
            return None;
        }
        (!range.is_empty() && range.end <= self.file_rows).then_some(range)
    }

    pub(super) async fn observe(&self, range: Range<u64>, batch: &RecordBatch) {
        if range.is_empty()
            || range.end > self.file_rows
            || range.end - range.start != batch.num_rows() as u64
            || self.columns.iter().any(|(index, key)| {
                batch
                    .columns()
                    .get(*index)
                    .is_none_or(|column| column.data_type() != &key.0.layout)
            })
        {
            return;
        }
        let completed = {
            let mut pending = self.pending.lock().unwrap();
            let Some(observation) = pending.as_mut() else {
                return;
            };
            if !observation.mark(range) {
                return;
            }
            for ((index, _), bytes) in self.columns.iter().zip(&mut observation.bytes) {
                *bytes += batch.column(*index).get_array_memory_size() as u64;
            }
            if observation.rows != self.file_rows {
                return;
            }
            pending.take()
        };
        if let Some(completed) = completed {
            for ((_, key), bytes) in self.columns.iter().zip(completed.bytes) {
                let measured = ColumnWidth(bytes as f64 / self.file_rows as f64);
                self.cache.insert_with_key(key, Arc::new(measured)).await;
            }
        }
    }

    /// Resolve the widths of this particular projection. The caller can use a
    /// narrower projection than the one the file was opened with.
    pub(super) async fn load(&self, schema: &Schema) -> BTreeMap<FieldId, f64> {
        let mut widths = BTreeMap::new();
        for field in schema.fields.iter().filter(|field| may_need_width(field)) {
            let key = ColumnWidthKey(WidthProjection::new(field));
            if let Some(width) = self.cache.get_with_key(&key).await {
                widths.insert(field.id, width.0);
            }
        }
        widths
    }
}
