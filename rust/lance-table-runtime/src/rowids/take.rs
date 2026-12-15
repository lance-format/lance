// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder, LanceCache};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_table::format::RowIdMeta;
use lance_table::rowids::{
    InlineRowIdSpan, inspect_inline_row_id_span, read_row_ids, segment::U64Segment,
};

use super::get_row_id_index_with_cache;
use crate::Table;
use crate::caches::RowIdIndexKey;
use crate::io::deletion::read_table_deletion_file;

/// Maximum number of span-overlapping candidate fragments handled by direct
/// inline wire lookup in `Dataset` before falling back to the general index /
/// group path.
#[doc(hidden)]
pub const INLINE_WIRE_MAX_CANDIDATE_FRAGMENTS: usize = 16;

/// A dense fragment maps an ID to a physical offset by subtraction. Cache only
/// its endpoints and manifest slot. Prefix maxima let a point lookup skip
/// disjoint ranges and still find old and new copies after an update.
#[derive(DeepSizeOf)]
struct InlineRowIdRange {
    start: u64,
    end: u64,
    prefix_end: u64,
    slot: usize,
}

struct InlineRowIdRangesKey<'a> {
    version: u64,
    e_tag: Option<&'a str>,
}

impl CacheKey for InlineRowIdRangesKey<'_> {
    type ValueType = Option<Vec<InlineRowIdRange>>;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "inline_row_id_ranges/{}/{}",
            self.version,
            self.e_tag.unwrap_or_default()
        )
        .into()
    }

    fn type_name() -> &'static str {
        "InlineRowIdRanges"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.inline-row-id-ranges", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_str(self.e_tag.unwrap_or_default());
    }
}

fn inline_row_id_ranges(table: &Table) -> Result<Option<Vec<InlineRowIdRange>>> {
    let mut ranges = Vec::new();
    for (slot, fragment) in table.iter_fragments().enumerate() {
        let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
            return Ok(None);
        };
        // A protobuf sequence with one Range (two u64 varints) fits in 32
        // bytes. Avoid decoding an arbitrarily large inline array to reject it.
        if data.len() > 32 {
            return Ok(None);
        }
        let sequence = read_row_ids(data)?;
        let [U64Segment::Range(range)] = sequence.segments() else {
            return Ok(None);
        };
        // Leave legacy or unrepresentable physical addresses to the existing index.
        if u32::try_from(fragment.id).is_err()
            || range.end.saturating_sub(range.start) > u64::from(u32::MAX) + 1
            || slot > 0 && table.manifest.fragments[slot - 1].id >= fragment.id
        {
            return Ok(None);
        }
        if range.is_empty() {
            continue;
        }
        ranges.push(InlineRowIdRange {
            start: range.start,
            end: range.end,
            prefix_end: 0,
            slot,
        });
    }
    ranges.sort_unstable_by_key(|range| range.start);
    let mut prefix_end = 0;
    for range in &mut ranges {
        prefix_end = prefix_end.max(range.end);
        range.prefix_end = prefix_end;
    }
    Ok(Some(ranges))
}

/// Declared inclusive ID span of one validated inline fragment in a snapshot,
/// used by `Dataset`'s bounded direct wire lookup path (`with_deletions=true`).
///
/// Prefix maxima let a lookup skip disjoint spans in O(log F) and still find
/// old and new copies after an update.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, DeepSizeOf)]
pub struct InlineRowIdSpanEntry {
    /// Declared inclusive minimum row ID in this fragment.
    pub start: u64,
    /// Declared inclusive maximum row ID in this fragment.
    pub end: u64,
    /// Maximum `end` across `0..=idx` in sorted-by-`start` order.
    pub prefix_end: u64,
    /// Index into `table.manifest.fragments`.
    pub slot: usize,
    /// `Some(start)` when the entire fragment sequence is a single non-empty
    /// `U64Segment::Range(start..end)`, enabling O(1) subtraction lookup.
    pub single_range_start: Option<u64>,
    /// `true` when non-empty segments appear in strictly increasing order.
    pub is_monotonic: bool,
}

struct InlineRowIdSpansKey<'a> {
    version: u64,
    e_tag: Option<&'a str>,
}

impl CacheKey for InlineRowIdSpansKey<'_> {
    type ValueType = Option<Vec<InlineRowIdSpanEntry>>;

    fn key(&self) -> Cow<'_, str> {
        format!(
            "inline_row_id_spans/{}/{}",
            self.version,
            self.e_tag.unwrap_or_default()
        )
        .into()
    }

    fn type_name() -> &'static str {
        "InlineRowIdSpans"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.inline-row-id-spans", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.version);
        builder.write_str(self.e_tag.unwrap_or_default());
    }
}

fn inline_row_id_spans(table: &Table) -> Result<Option<Vec<InlineRowIdSpanEntry>>> {
    let mut spans = Vec::new();
    for (slot, fragment) in table.iter_fragments().enumerate() {
        let Some(RowIdMeta::Inline(data)) = &fragment.row_id_meta else {
            return Ok(None);
        };
        // Leave legacy or unrepresentable fragment IDs to the existing index.
        if u32::try_from(fragment.id).is_err()
            || slot > 0 && table.manifest.fragments[slot - 1].id >= fragment.id
        {
            return Ok(None);
        }
        let Some(span) = inspect_inline_row_id_span(data) else {
            return Ok(None);
        };
        match span {
            InlineRowIdSpan::Empty => continue,
            InlineRowIdSpan::NonEmpty {
                min,
                max,
                single_range_start,
                is_monotonic,
            } => {
                spans.push(InlineRowIdSpanEntry {
                    start: min,
                    end: max,
                    prefix_end: 0,
                    slot,
                    single_range_start,
                    is_monotonic,
                });
            }
        }
    }
    spans.sort_unstable_by_key(|span| span.start);
    let mut prefix_end = 0;
    for span in &mut spans {
        prefix_end = prefix_end.max(span.end);
        span.prefix_end = prefix_end;
    }
    Ok(Some(spans))
}

/// Load or compute the cached declared-bound spans for a snapshot whose
/// fragments are all eligible for bounded direct inline wire lookup.
///
/// Workspace-internal helper shared by `lance-table-runtime` and `lance`.
#[doc(hidden)]
pub async fn cached_inline_row_id_spans(
    table: &Table,
    cache: &LanceCache,
) -> Result<Arc<Option<Vec<InlineRowIdSpanEntry>>>> {
    let (cache, e_tag) = table.state.row_visibility_cache(&table.manifest, cache);
    let key = InlineRowIdSpansKey {
        version: table.manifest.version,
        e_tag,
    };
    cache
        .get_or_insert_with_key(key, || async { inline_row_id_spans(table) })
        .await
}

/// Resolve one stable ID using only a dense inline snapshot and its candidate
/// deletion files. The outer None means the snapshot needs the general index;
/// the inner None means the ID is missing or deleted.
async fn lookup_inline_row_id(
    table: &Table,
    row_id: u64,
    with_deletions: bool,
    cache: &LanceCache,
) -> Result<Option<Option<RowAddress>>> {
    let (cache, e_tag) = table.state.row_visibility_cache(&table.manifest, cache);
    let key = InlineRowIdRangesKey {
        version: table.manifest.version,
        e_tag,
    };
    let ranges = cache
        .get_or_insert_with_key(key, || async { inline_row_id_ranges(table) })
        .await?;
    let Some(ranges) = ranges.as_ref() else {
        return Ok(None);
    };
    let lower = ranges.partition_point(|range| range.prefix_end <= row_id);
    let upper = ranges.partition_point(|range| range.start <= row_id);
    let mut lookups = Vec::new();
    for idx in lower..upper {
        let range = &ranges[idx];
        if range.end <= row_id {
            continue;
        }
        let fragment = &table.manifest.fragments[range.slot];
        let address = RowAddress::new_from_parts(fragment.id as u32, (row_id - range.start) as u32);
        // The general ignore-deletions index also applies tombstones to a
        // fragment whose span overlaps another, even for its unique IDs.
        let overlaps = idx > 0 && ranges[idx - 1].prefix_end > range.start
            || ranges
                .get(idx + 1)
                .is_some_and(|next| next.start < range.end);
        lookups.push(async move {
            if (with_deletions || overlaps)
                && let Some(file) = &fragment.deletion_file
                && read_table_deletion_file(table, fragment.id, file)
                    .await?
                    .contains(address.row_offset())
            {
                return Ok(None);
            }
            Ok::<_, Error>(Some(address))
        });
    }
    let mut live = None;
    let mut candidates =
        futures::stream::iter(lookups).buffer_unordered(table.state.object_store.io_parallelism());
    while let Some(candidate) = candidates.try_next().await? {
        if let Some(address) = candidate
            && live.replace(address).is_some()
        {
            return Err(Error::internal(format!(
                "row id index corrupt: stable row id {row_id} is live in multiple fragments"
            )));
        }
    }
    Ok(Some(live))
}

#[doc(hidden)]
pub async fn try_resolve_point_take_row_id(
    table: &Table,
    row_id: u64,
    with_deletions: bool,
) -> Result<Option<Option<RowAddress>>> {
    let cache = table
        .state
        .session
        .index_cache()
        .with_key_prefix(table.uri());
    let (scoped_cache, e_tag) = table.state.row_visibility_cache(&table.manifest, &cache);
    if let Some(index) = scoped_cache
        .get_with_key(&RowIdIndexKey {
            version: table.manifest.version,
            with_deletions,
            e_tag,
        })
        .await
    {
        return Ok(Some(index.get(row_id)?));
    }
    lookup_inline_row_id(table, row_id, with_deletions, &cache).await
}

pub async fn resolve_take_row_ids(
    table: &Table,
    row_ids: &[u64],
    with_deletions: bool,
) -> Result<Option<Vec<Option<RowAddress>>>> {
    if !table.manifest.uses_stable_row_ids() {
        return Ok(None);
    }
    if let [id] = row_ids
        && let Some(address) = try_resolve_point_take_row_id(table, *id, with_deletions).await?
    {
        return Ok(Some(vec![address]));
    }
    let cache = table
        .state
        .session
        .index_cache()
        .with_key_prefix(table.uri());
    get_row_id_index_with_cache(table, with_deletions, &cache)
        .await?
        .map(|index| index.get_many(row_ids))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TableBuilder;
    use crate::test_util::{publish_manifest, write_file};
    use arrow_array::record_batch;
    use lance_core::datatypes::Schema;
    use lance_core::utils::deletion::DeletionVector;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::object_store::ObjectStore;
    use lance_table::format::{
        DataStorageFormat, DeletionFile, DeletionFileType, Fragment, Manifest, RowIdMeta,
    };
    use lance_table::io::deletion::write_deletion_file;
    use lance_table::rowids::{RowIdSequence, write_row_ids};
    use object_store::path::Path;

    #[tokio::test]
    async fn table_ignore_deletions_uses_declared_bitmap_bounds_for_overlap() {
        // Fragment 0 declares RangeWithBitmap 10..13 with bit 0 cleared (holds 11, 12);
        // row 11 (offset 0) is deleted. Fragment 1 holds Range 10..11 (row 10).
        // Declared bounds (10..=12 and 10..=10) overlap at 10, so `with_deletions = false`
        // must still apply fragment 0's deletion vector and return None for 11,
        // matching `get_row_id_index_with_cache(..., false)`.
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let f0_file = write_file(
            &store,
            &base,
            "0.lance",
            &record_batch!(("i", Int32, [11, 12])).unwrap(),
            version,
        )
        .await;
        let f1_file = write_file(
            &store,
            &base,
            "1.lance",
            &record_batch!(("i", Int32, [10])).unwrap(),
            version,
        )
        .await;

        use prost::Message;
        let seq0_bytes = lance_table::format::pb::RowIdSequence {
            segments: vec![lance_table::format::pb::U64Segment {
                segment: Some(
                    lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                        lance_table::format::pb::u64_segment::RangeWithBitmap {
                            start: 10,
                            end: 13,
                            bitmap: vec![0b0000_0110], // bits 1 and 2 set -> IDs 11, 12; endpoint hole at 10
                        },
                    ),
                ),
            }],
        }
        .encode_to_vec();
        // Verify we are testing the bitmap/holed declared-bounds case with endpoint hole.
        assert_eq!(
            inspect_inline_row_id_span(&seq0_bytes),
            Some(InlineRowIdSpan::NonEmpty {
                min: 10,
                max: 12,
                single_range_start: None,
                is_monotonic: true,
            })
        );

        let del0 = write_deletion_file(&base, 0, 1, &DeletionVector::from_iter([0u32]), &store, 0)
            .await
            .unwrap();
        let frag0 = Fragment {
            files: vec![f0_file],
            physical_rows: Some(2),
            row_id_meta: Some(RowIdMeta::Inline(seq0_bytes.into())),
            deletion_file: del0,
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![f1_file],
            physical_rows: Some(1),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(10..11)).into(),
            )),
            ..Fragment::new(1)
        };

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(vec![frag0, frag1]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 100;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        let table_cache = table
            .state
            .session
            .index_cache()
            .with_key_prefix(table.uri());
        let spans = cached_inline_row_id_spans(&table, &table_cache)
            .await
            .unwrap();
        let spans = spans.as_ref().as_ref().expect("inline spans computed");
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (10, 12));
        assert_eq!((spans[1].start, spans[1].end), (10, 10));
        // Table's point-take fast path falls back on non-range bitmap fragments
        // to preserve Table's missing-deletion-file error boundary.
        assert_eq!(
            try_resolve_point_take_row_id(&table, 11, false)
                .await
                .unwrap(),
            None
        );
        let resolved = resolve_take_row_ids(&table, &[11], false)
            .await
            .unwrap()
            .unwrap();
        let fresh = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        let cache = fresh
            .state
            .session
            .index_cache()
            .with_key_prefix(fresh.uri());
        let oracle = get_row_id_index_with_cache(&fresh, false, &cache)
            .await
            .unwrap()
            .unwrap()
            .get(11)
            .unwrap();
        assert_eq!(resolved, vec![None]);
        assert_eq!(resolved[0], oracle);
    }

    #[tokio::test]
    async fn table_multi_id_take_preserves_missing_deletion_file_error_outside_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let f0_file = write_file(
            &store,
            &base,
            "0.lance",
            &record_batch!(("i", Int32, [0, 1, 2, 3])).unwrap(),
            version,
        )
        .await;
        let f1_file = write_file(
            &store,
            &base,
            "1.lance",
            &record_batch!(("i", Int32, [4, 5, 6, 7])).unwrap(),
            version,
        )
        .await;

        let frag0 = Fragment {
            files: vec![f0_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(0..4)).into(),
            )),
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![f1_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 999,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            }),
            ..Fragment::new(1)
        };

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(vec![frag0, frag1]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 200;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        // Multi-ID `Table::resolve_take_row_ids` with `with_deletions = true`
        // must still load all deletion files and fail on frag1's missing file.
        assert!(resolve_take_row_ids(&table, &[0, 1], true).await.is_err());
    }

    #[tokio::test]
    async fn table_single_id_bitmap_take_preserves_missing_deletion_file_error_outside_candidates()
    {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let f0_file = write_file(
            &store,
            &base,
            "0.lance",
            &record_batch!(("i", Int32, [0, 2, 3])).unwrap(),
            version,
        )
        .await;
        let f1_file = write_file(
            &store,
            &base,
            "1.lance",
            &record_batch!(("i", Int32, [100, 101, 102, 103])).unwrap(),
            version,
        )
        .await;

        use prost::Message;
        let seq0_bytes = lance_table::format::pb::RowIdSequence {
            segments: vec![lance_table::format::pb::U64Segment {
                segment: Some(
                    lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                        lance_table::format::pb::u64_segment::RangeWithBitmap {
                            start: 0,
                            end: 4,
                            bitmap: vec![0b0000_1101], // IDs 0, 2, 3
                        },
                    ),
                ),
            }],
        }
        .encode_to_vec();

        let frag0 = Fragment {
            files: vec![f0_file],
            physical_rows: Some(3),
            row_id_meta: Some(RowIdMeta::Inline(seq0_bytes.into())),
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![f1_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 999,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            }),
            ..Fragment::new(1)
        };

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(vec![frag0, frag1]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 200;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        // Single-ID `Table::resolve_take_row_ids` over a bitmap fragment must
        // fall back to full index load and surface frag1's missing deletion file.
        assert!(resolve_take_row_ids(&table, &[0], true).await.is_err());
    }

    #[tokio::test]
    async fn table_single_id_adjacent_wire_ranges_keep_fast_path_past_unrelated_missing_deletion() {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let f0_file = write_file(
            &store,
            &base,
            "0.lance",
            &record_batch!(("i", Int32, [0, 1, 2, 3])).unwrap(),
            version,
        )
        .await;
        let f1_file = write_file(
            &store,
            &base,
            "1.lance",
            &record_batch!(("i", Int32, [100, 101, 102, 103])).unwrap(),
            version,
        )
        .await;

        // Encode two contiguous wire ranges `0..2` and `2..4` that `read_row_ids`
        // folds into a single `Range(0..4)`.
        use prost::Message;
        let seq0_bytes = lance_table::format::pb::RowIdSequence {
            segments: vec![
                lance_table::format::pb::U64Segment {
                    segment: Some(lance_table::format::pb::u64_segment::Segment::Range(
                        lance_table::format::pb::u64_segment::Range { start: 0, end: 2 },
                    )),
                },
                lance_table::format::pb::U64Segment {
                    segment: Some(lance_table::format::pb::u64_segment::Segment::Range(
                        lance_table::format::pb::u64_segment::Range { start: 2, end: 4 },
                    )),
                },
            ],
        }
        .encode_to_vec();

        let frag0 = Fragment {
            files: vec![f0_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(seq0_bytes.into())),
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![f1_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 999,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            }),
            ..Fragment::new(1)
        };

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(vec![frag0, frag1]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 200;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        // Matches baseline single-range folding: querying id 0 succeeds without
        // touching unrelated frag1's missing deletion file.
        assert_eq!(
            resolve_take_row_ids(&table, &[0], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 0))]
        );
        assert_eq!(
            resolve_take_row_ids(&table, &[3], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(0, 3))]
        );
    }

    #[tokio::test]
    async fn table_single_id_five_adjacent_wire_ranges_over_32_bytes_surfaces_unrelated_missing_deletion()
     {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let f0_file = write_file(
            &store,
            &base,
            "0.lance",
            &record_batch!(("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])).unwrap(),
            version,
        )
        .await;
        let f1_file = write_file(
            &store,
            &base,
            "1.lance",
            &record_batch!(("i", Int32, [100, 101, 102, 103])).unwrap(),
            version,
        )
        .await;

        // Five contiguous wire ranges `0..2`..`8..10` encode to > 32 bytes, so
        // Table's 32-byte eligibility gate falls back to full index load and
        // surfaces frag1's missing deletion file.
        use prost::Message;
        let seq0_bytes = lance_table::format::pb::RowIdSequence {
            segments: [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
                .into_iter()
                .map(|(start, end)| lance_table::format::pb::U64Segment {
                    segment: Some(lance_table::format::pb::u64_segment::Segment::Range(
                        lance_table::format::pb::u64_segment::Range { start, end },
                    )),
                })
                .collect(),
        }
        .encode_to_vec();
        assert!(seq0_bytes.len() > 32, "encoded len={}", seq0_bytes.len());

        let frag0 = Fragment {
            files: vec![f0_file],
            physical_rows: Some(10),
            row_id_meta: Some(RowIdMeta::Inline(seq0_bytes.into())),
            ..Fragment::new(0)
        };
        let frag1 = Fragment {
            files: vec![f1_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 999,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            }),
            ..Fragment::new(1)
        };

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(vec![frag0, frag1]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 200;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        assert!(resolve_take_row_ids(&table, &[0], true).await.is_err());
    }

    #[tokio::test]
    async fn table_single_id_seventeen_overlapping_ranges_keeps_fast_path_past_unrelated_missing_deletion()
     {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = ObjectStore::local();
        let version = ConcreteFileVersion::V2_1;

        let mut fragments = Vec::new();
        for frag_id in 0..17u64 {
            let file = write_file(
                &store,
                &base,
                &format!("{frag_id}.lance"),
                &record_batch!(("i", Int32, [0, 1, 2, 3])).unwrap(),
                version,
            )
            .await;
            let deletion_file = if frag_id < 16 {
                write_deletion_file(
                    &base,
                    frag_id,
                    1,
                    &DeletionVector::from_iter([0u32]),
                    &store,
                    0,
                )
                .await
                .unwrap()
            } else {
                None
            };
            fragments.push(Fragment {
                files: vec![file],
                physical_rows: Some(4),
                row_id_meta: Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(0..4)).into(),
                )),
                deletion_file,
                ..Fragment::new(frag_id)
            });
        }
        // Unrelated 18th fragment with missing deletion file must not be read.
        let extra_file = write_file(
            &store,
            &base,
            "17.lance",
            &record_batch!(("i", Int32, [100, 101, 102, 103])).unwrap(),
            version,
        )
        .await;
        fragments.push(Fragment {
            files: vec![extra_file],
            physical_rows: Some(4),
            row_id_meta: Some(RowIdMeta::Inline(
                write_row_ids(&RowIdSequence::from(100..104)).into(),
            )),
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 999,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            }),
            ..Fragment::new(17)
        });

        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(fragments),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = 200;
        publish_manifest(&store, &base, &mut manifest).await;

        let table = TableBuilder::from_uri(dir.path().to_str().unwrap())
            .load()
            .await
            .unwrap();
        assert_eq!(
            resolve_take_row_ids(&table, &[0], true)
                .await
                .unwrap()
                .unwrap(),
            vec![Some(RowAddress::new_from_parts(16, 0))]
        );
    }
}
