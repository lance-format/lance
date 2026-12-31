// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Decide whether to defer small columns to ordinary partition reads. This
//! changes neither the query strategy nor the contents of an existing entry.

use std::any::Any;
use std::sync::Arc;

use arrow_schema::DataType;
use lance_encoding::decoder::{ColumnInfo, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::bq::RQRotationType;
use lance_index::vector::bq::planes::plane_columns;
use lance_index::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitQuantizationMetadata,
};
use lance_index::vector::ivf::storage::IvfModel;
use lance_io::storage::DEFAULT_MAX_IOP_SIZE;

use super::{
    FlatIndex, IvfQuantizationStorage, IvfSubIndex, OriginLatencyClass, Quantization,
    RabitCacheLayout, RabitScan, ResidentColumnsSetting,
};

/// Mirrors `lance_file::reader::single_get::single_get_range_enabled`:
/// enabled by default; set `LANCE_FILE_SINGLE_GET_RANGE=0` (or false/no/off) to disable.
fn single_get_range_enabled() -> bool {
    single_get_range_enabled_value(std::env::var("LANCE_FILE_SINGLE_GET_RANGE").ok().as_deref())
}

fn single_get_range_enabled_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => !matches!(
            value.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        None => true,
    }
}

pub(super) fn keep_resident<S: IvfSubIndex + 'static, Q: Quantization + 'static>(
    admission: ResidentColumnsSetting,
    storage: &IvfQuantizationStorage<Q>,
    partitions: usize,
    origin: OriginLatencyClass,
    scan: Option<&dyn RabitScan>,
    block_size: usize,
) -> bool {
    match admission {
        ResidentColumnsSetting::Off => false,
        ResidentColumnsSetting::On => true,
        ResidentColumnsSetting::Auto => {
            S::name() != FlatIndex::name()
                || origin != OriginLatencyClass::High
                || !single_get_range_enabled()
                || !prefer_partition_reads(storage, partitions, scan, block_size)
        }
    }
}

// Native sign and ex planes have a fixed, flat physical schema. Decline
// extensions and files where we cannot identify the actual code projection.
fn prefer_partition_reads<Q: Quantization + 'static>(
    storage: &IvfQuantizationStorage<Q>,
    partitions: usize,
    scan: Option<&dyn RabitScan>,
    block_size: usize,
) -> bool {
    // Deferring small columns switches non-plane native caches from code-only
    // `PartitionCodes` to full `PartitionEntry`, whose `DeepSizeOf` and disk
    // codec include `rotate_mat` per partition (O(nlist * dim^2)). Even
    // `Planes` falls back to `PartitionEntry` during Fast-to-Accurate
    // reranking, so preserve the prior resident policy for `Matrix` rotation.
    if let Some(meta) = (storage.metadata() as &dyn Any).downcast_ref::<RabitQuantizationMetadata>()
        && (meta.rotation_type == RQRotationType::Matrix || meta.rotate_mat.is_some())
    {
        return false;
    }
    let file = storage.reader().metadata();
    let ivf = storage.ivf();
    let fields = &storage.file_schema().fields;
    if !matches!(
        file.version,
        ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
    ) || partitions != ivf.num_partitions()
        || fields.len() != plane_columns(0).len() + plane_columns(1).len()
        || file.column_infos.len() != fields.len()
    {
        return false;
    }
    let mut columns = Vec::with_capacity(fields.len());
    for (id, field) in fields.iter().enumerate() {
        let Some(plane) = (0..=1).find(|&p| plane_columns(p).contains(&field.name.as_str())) else {
            return false;
        };
        if fields[..id].iter().any(|f| f.name == field.name) {
            return false;
        }
        columns.push(Column { plane, code: false });
    }
    let Ok(codes) = storage.partition_codes_projection() else {
        return false;
    };
    if codes.column_indices.len() != 2 {
        return false;
    }
    for index in codes.column_indices {
        let Some(column) = columns.get_mut(index as usize) else {
            return false;
        };
        column.code = true;
    }
    for (field, column) in fields.iter().zip(&columns) {
        let expected_code = matches!(
            field.name.as_str(),
            RABIT_CODE_COLUMN | RABIT_BLOCKED_EX_CODE_COLUMN
        );
        if column.code != expected_code {
            return false;
        }
        match (column.code, field.data_type()) {
            (true, DataType::FixedSizeList(item, n))
                if n > 0 && item.data_type() == &DataType::UInt8 => {}
            (false, DataType::UInt64 | DataType::Float32) => {}
            _ => return false,
        }
    }
    let check_planes = scan.is_some_and(|s| s.cache_layout() == RabitCacheLayout::Planes);
    fragmented(
        ivf,
        &file.column_infos,
        &columns,
        file.num_rows,
        file.file_size(),
        block_size as u64,
        check_planes,
    )
}

#[derive(Clone, Copy)]
struct Column {
    plane: u8,
    code: bool,
}

// Bound the open-time walk independently of the file's row count. Only keep
// cursors for the columns and offsets for one partition. A planning miss
// leaves the ordinary Auto admission unchanged.
const MAX_PARTITIONS: usize = 65_536;
const MAX_BUFFERS_PER_PARTITION: usize = 64;
const MAX_BUFFERS: usize = 1 << 20;

// Conservative bounds matching `SingleGetIndex::plan_span`. Check plane 0
// unconditionally (for `Fast` sign-only reads) and plane 1 when `Planes`
// caching is active so a narrow plane read never spans the other plane's codes.
const MAX_WASTE: u64 = 64 * 1024;

#[derive(Default)]
struct Span {
    start: Option<u64>,
    end: u64,
    waste: u64,
}

impl Span {
    fn add(&mut self, start: u64, end: u64, limit: u64) -> bool {
        if self.start.is_some() {
            if start < self.end {
                return false;
            }
            self.waste += start - self.end;
        }
        self.end = end;
        end - *self.start.get_or_insert(start) <= limit && self.waste <= MAX_WASTE
    }
}

fn fragmented(
    ivf: &IvfModel,
    infos: &[Arc<ColumnInfo>],
    columns: &[Column],
    rows: u64,
    size: u64,
    gap: u64,
    check_planes: bool,
) -> bool {
    if ivf.offsets.len() != ivf.lengths.len()
        || ivf.lengths.len() > MAX_PARTITIONS
        || infos.len() != columns.len()
        || infos
            .iter()
            .enumerate()
            .any(|(i, c)| c.index as usize != i || !c.buffer_offsets_and_sizes.is_empty())
    {
        return false;
    }
    let limit = FileReaderOptions::default()
        .read_chunk_size
        .min(*DEFAULT_MAX_IOP_SIZE)
        .min(16 << 20);
    let mut cursors = vec![0; columns.len()];
    let mut buffers = Vec::with_capacity(MAX_BUFFERS_PER_PARTITION);
    let mut remaining = MAX_BUFFERS;
    let mut next = 0usize;
    let mut file_end = 0;
    let mut small_end = None;
    let mut runs = 0usize;
    let mut nonempty = 0usize;
    let mut coalesceable = 0usize;
    for (&offset, &length) in ivf.offsets.iter().zip(&ivf.lengths) {
        let Some(end) = offset.checked_add(length as usize) else {
            return false;
        };
        if offset != next || end as u64 > rows {
            return false;
        }
        next = end;
        if length == 0 {
            continue;
        }
        nonempty += 1;
        buffers.clear();
        let mut plane_has_exact_page = [false; 2];
        for (id, info) in infos.iter().enumerate() {
            let mut left = u64::from(length);
            let mut col_pages = 0usize;
            while left != 0 {
                let Some(page) = info.page_infos.get(cursors[id]) else {
                    return false;
                };
                if page.num_rows == 0
                    || page.num_rows > left
                    || !matches!(&page.encoding, PageEncoding::Structural(enc) if matches!(enc.layout, Some(Layout::FullZipLayout(_) | Layout::MiniBlockLayout(_))))
                    || page.buffer_offsets_and_sizes.is_empty()
                    || page.buffer_offsets_and_sizes.len()
                        > MAX_BUFFERS_PER_PARTITION - buffers.len()
                    || page.buffer_offsets_and_sizes.len() > remaining
                {
                    return false;
                }
                left -= page.num_rows;
                col_pages += 1;
                cursors[id] += 1;
                remaining -= page.buffer_offsets_and_sizes.len();
                let before = buffers.len();
                for &(start, bytes) in page.buffer_offsets_and_sizes.iter() {
                    if bytes == 0 {
                        continue;
                    }
                    let Some(end) = start.checked_add(bytes) else {
                        return false;
                    };
                    if end > size {
                        return false;
                    }
                    buffers.push((start, end, columns[id]));
                }
                if buffers.len() == before {
                    return false;
                }
            }
            if col_pages == 1 {
                plane_has_exact_page[columns[id].plane as usize] = true;
            }
        }
        buffers.sort_unstable_by_key(|b| b.0);
        let mut whole = Span::default();
        let mut planes = [Span::default(), Span::default()];
        let mut whole_ok = plane_has_exact_page[0] || plane_has_exact_page[1];
        let mut plane_ok = plane_has_exact_page;
        for &(start, end, col) in &buffers {
            if start < file_end {
                return false;
            }
            file_end = end;
            if whole_ok {
                whole_ok = whole.add(start, end, limit);
            }
            let p = col.plane as usize;
            if plane_ok[p] {
                plane_ok[p] = planes[p].add(start, end, limit);
            }
            if !col.code {
                // `ResidentColumnStore::load` uses `read_stream_projected`
                // without cloud burst coalescing, so gaps wider than `gap`
                // (`block_size`) split into separate requests.
                if small_end.is_none_or(|last| start - last > gap) {
                    runs += 1;
                }
                small_end = Some(end);
            }
        }
        if whole_ok && plane_ok[0] && (!check_planes || plane_ok[1]) {
            coalesceable += 1;
        }
    }
    next as u64 == rows
        && nonempty > 1
        && coalesceable.saturating_mul(10) >= nonempty.saturating_mul(9)
        && runs >= nonempty.div_ceil(2).max(2)
        && infos
            .iter()
            .zip(cursors)
            .all(|(c, n)| c.page_infos.len() == n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_encoding::decoder::PageInfo;
    use lance_encoding::format::metadata::PageLayout;

    // For each plane a code page is next to its small column. Offsets vary
    // independently of the file rows and partition directory.
    fn column(id: u32, pages: &[(u64, u64, u64)]) -> Arc<ColumnInfo> {
        let pages = pages
            .iter()
            .map(|&(num_rows, offset, bytes)| PageInfo {
                num_rows,
                priority: 0,
                encoding: PageEncoding::Structural(Box::new(PageLayout {
                    layout: Some(Layout::FullZipLayout(Default::default())),
                })),
                buffer_offsets_and_sizes: Arc::new([(offset, bytes)]),
            })
            .collect();
        Arc::new(ColumnInfo::new(id, pages, Vec::new(), Default::default()))
    }

    #[test]
    fn physical_pages_decide_whether_to_defer_small_columns() {
        let mut ivf = IvfModel::empty();
        for rows in [4096, 0, 4096] {
            ivf.add_partition(rows);
        }
        let columns = [
            Column {
                plane: 0,
                code: true,
            },
            Column {
                plane: 0,
                code: false,
            },
            Column {
                plane: 1,
                code: true,
            },
            Column {
                plane: 1,
                code: false,
            },
        ];
        let unit = 1 << 16;
        let layout = |stride: u64, offsets: [u64; 4]| -> Vec<_> {
            offsets
                .into_iter()
                .enumerate()
                .map(|(i, off)| {
                    let bytes = [unit, unit, 8 * unit, unit][i];
                    column(
                        i as u32,
                        &[
                            (4096, off * unit, bytes),
                            (4096, (off + stride) * unit, bytes),
                        ],
                    )
                })
                .collect()
        };
        let eligible = |ivf: &IvfModel, infos: &[Arc<ColumnInfo>], gap| {
            fragmented(ivf, infos, &columns, 8192, 32 * unit, gap, true)
        };
        let mut infos = layout(11, [0, 1, 2, 10]);
        assert!(eligible(&ivf, &infos, 4096));
        // A wide scheduler gap can already combine a small-column scan.
        assert!(!eligible(&ivf, &infos, 8 * unit));
        // A sign-only read spanning the large ex code would waste bandwidth.
        assert!(!eligible(&ivf, &layout(11, [0, 9, 1, 10]), 4096));
        // Column-major output with pages crossing partition boundaries.
        let old = [
            column(0, &[(8192, 0, 2 * unit)]),
            column(1, &[(8192, 2 * unit, 2 * unit)]),
            column(2, &[(8192, 4 * unit, 16 * unit)]),
            column(3, &[(8192, 20 * unit, 2 * unit)]),
        ];
        assert!(!eligible(&ivf, &old, 4096));
        infos[2] = column(
            2,
            &[
                (2048, 2 * unit, 4 * unit),
                (2048, 6 * unit, 4 * unit),
                (4096, 13 * unit, 8 * unit),
            ],
        );
        assert!(eligible(&ivf, &infos, 4096));
        for bad in [
            column(2, &[(8192, 2 * unit, 8 * unit)]),
            column(2, &[(4096, u64::MAX, 1)]),
            column(2, &[(4096, unit, 8 * unit), (4096, 13 * unit, 8 * unit)]),
            column(2, &[(4096, 2 * unit, 8 * unit)]),
        ] {
            infos[2] = bad;
            assert!(!eligible(&ivf, &infos, 4096));
        }
        let infos = layout(11, [0, 1, 2, 10]);
        ivf.offsets[2] = usize::MAX;
        assert!(!eligible(&ivf, &infos, 4096));
        ivf.offsets.pop();
        assert!(!eligible(&ivf, &infos, 4096));
    }

    #[test]
    fn fragmented_handles_low_dim_gaps_multipage_coverage_and_skew() {
        let columns = [
            Column {
                plane: 0,
                code: true,
            },
            Column {
                plane: 0,
                code: false,
            },
            Column {
                plane: 1,
                code: true,
            },
            Column {
                plane: 1,
                code: false,
            },
        ];

        // 1) Low-dim (DEEP-like 96d, 4095 rows/part): ex_code = 262,080 B (< 256 KiB
        // legacy CLOUD_GAP), yet wider than S3 block_size (64 KiB). Must defer.
        let mut ivf_deep = IvfModel::empty();
        for _ in 0..4 {
            ivf_deep.add_partition(4095);
        }
        let (sign_b, small0_b, ex_b, small1_b) = (49_140u64, 81_900u64, 262_080u64, 32_760u64);
        let stride = sign_b + small0_b + ex_b + small1_b;
        let deep_infos: Vec<_> = [
            (0u64, sign_b),
            (sign_b, small0_b),
            (sign_b + small0_b, ex_b),
            (sign_b + small0_b + ex_b, small1_b),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (rel, sz))| {
            let pages: Vec<_> = (0..4u64).map(|p| (4095, p * stride + rel, sz)).collect();
            column(i as u32, &pages)
        })
        .collect();
        assert!(fragmented(
            &ivf_deep,
            &deep_infos,
            &columns,
            4 * 4095,
            4 * stride,
            64 * 1024,
            false
        ));
        assert!(fragmented(
            &ivf_deep,
            &deep_infos,
            &columns,
            4 * 4095,
            4 * stride,
            64 * 1024,
            true
        ));

        // 2) Exact single-page coverage (`SingleGetIndex::plan_span` parity):
        //    (a) All-multipage partition (every column split into 2 aligned pages) -> rejected.
        //    (b) Mixed single/multipage (small column split into 2 pages, code single-page) -> accepted.
        //    (c) Plane 1 lacking an exact single page (both Plane 1 cols split into 2 pages) ->
        //        rejected when check_planes=true, accepted when check_planes=false.
        let unit = 1u64 << 16;
        let mut ivf2 = IvfModel::empty();
        ivf2.add_partition(4096);
        ivf2.add_partition(4096);

        // (a) All columns split in partition 0:
        let all_multi = [
            column(
                0,
                &[
                    (2048, 0, unit),
                    (2048, unit, unit),
                    (4096, 12 * unit, 2 * unit),
                ],
            ),
            column(
                1,
                &[
                    (2048, 2 * unit, unit),
                    (2048, 3 * unit, unit),
                    (4096, 14 * unit, 2 * unit),
                ],
            ),
            column(
                2,
                &[
                    (2048, 4 * unit, 3 * unit),
                    (2048, 7 * unit, 3 * unit),
                    (4096, 16 * unit, 6 * unit),
                ],
            ),
            column(
                3,
                &[
                    (2048, 10 * unit, unit),
                    (2048, 11 * unit, unit),
                    (4096, 22 * unit, 2 * unit),
                ],
            ),
        ];
        assert!(!fragmented(
            &ivf2,
            &all_multi,
            &columns,
            8192,
            32 * unit,
            4096,
            false
        ));

        // (b) Small column split in partition 0 while code columns have 1 exact page:
        let mixed_small_split = [
            column(0, &[(4096, 0, 2 * unit), (4096, 12 * unit, 2 * unit)]),
            column(
                1,
                &[
                    (2048, 2 * unit, unit),
                    (2048, 3 * unit, unit),
                    (4096, 14 * unit, 2 * unit),
                ],
            ),
            column(
                2,
                &[(4096, 4 * unit, 6 * unit), (4096, 16 * unit, 6 * unit)],
            ),
            column(
                3,
                &[
                    (2048, 10 * unit, unit),
                    (2048, 11 * unit, unit),
                    (4096, 22 * unit, 2 * unit),
                ],
            ),
        ];
        assert!(fragmented(
            &ivf2,
            &mixed_small_split,
            &columns,
            8192,
            32 * unit,
            4096,
            true
        ));

        // (c) Plane 1 has NO exact single page in partition 0, while Plane 0 does:
        let plane1_no_exact = [
            column(0, &[(4096, 0, 2 * unit), (4096, 12 * unit, 2 * unit)]),
            column(
                1,
                &[(4096, 2 * unit, 2 * unit), (4096, 14 * unit, 2 * unit)],
            ),
            column(
                2,
                &[
                    (2048, 4 * unit, 3 * unit),
                    (2048, 7 * unit, 3 * unit),
                    (4096, 16 * unit, 6 * unit),
                ],
            ),
            column(
                3,
                &[
                    (2048, 10 * unit, unit),
                    (2048, 11 * unit, unit),
                    (4096, 22 * unit, 2 * unit),
                ],
            ),
        ];
        assert!(!fragmented(
            &ivf2,
            &plane1_no_exact,
            &columns,
            8192,
            32 * unit,
            4096,
            true
        ));
        assert!(fragmented(
            &ivf2,
            &plane1_no_exact,
            &columns,
            8192,
            32 * unit,
            4096,
            false
        ));

        // 3) Skewed outlier tolerance (>= 90% coalesceable): 10 partitions, 1 oversized (>8 MiB)
        //    still defers (9/10 = 90%), whereas 2 oversized (8/10 = 80%) rejects.
        let build_skewed = |oversized: usize| {
            let mut ivf = IvfModel::empty();
            let mut col_pages: [Vec<(u64, u64, u64)>; 4] = Default::default();
            let mut off = 0u64;
            for p in 0..10 {
                ivf.add_partition(4096);
                let ex_sz = if p < oversized { 10 << 20 } else { 4 * unit };
                let sizes = [unit, unit, ex_sz, unit];
                for (c, &sz) in sizes.iter().enumerate() {
                    col_pages[c].push((4096, off, sz));
                    off += sz;
                }
            }
            let infos: Vec<_> = col_pages
                .into_iter()
                .enumerate()
                .map(|(i, pages)| column(i as u32, &pages))
                .collect();
            (ivf, infos, off)
        };
        let (ivf_ok, infos_ok, sz_ok) = build_skewed(1);
        assert!(fragmented(
            &ivf_ok,
            &infos_ok,
            &columns,
            40_960,
            sz_ok,
            64 * 1024,
            false
        ));
        let (ivf_bad, infos_bad, sz_bad) = build_skewed(2);
        assert!(!fragmented(
            &ivf_bad,
            &infos_bad,
            &columns,
            40_960,
            sz_bad,
            64 * 1024,
            false
        ));
    }

    #[test]
    fn single_get_range_env_parsing_matches_file_reader() {
        for enabled in [None, Some("1"), Some("true"), Some("yes"), Some("on")] {
            assert!(
                single_get_range_enabled_value(enabled),
                "expected enabled for {enabled:?}"
            );
        }
        for disabled in ["0", "false", "FALSE", "no", "NO", "off", "OFF", " 0 "] {
            assert!(
                !single_get_range_enabled_value(Some(disabled)),
                "expected disabled for {disabled:?}"
            );
        }
    }
}
