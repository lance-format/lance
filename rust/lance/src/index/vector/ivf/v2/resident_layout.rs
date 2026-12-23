// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Decide whether to defer small columns to ordinary partition reads. This
//! changes neither the query strategy nor the contents of an existing entry.

use std::sync::Arc;

use arrow_schema::DataType;
use lance_encoding::decoder::{ColumnInfo, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::reader::FileReaderOptions;
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::bq::planes::plane_columns;
use lance_index::vector::bq::storage::{RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN};
use lance_index::vector::ivf::storage::IvfModel;
use lance_io::storage::DEFAULT_MAX_IOP_SIZE;

use super::{
    FlatIndex, IvfQuantizationStorage, IvfSubIndex, OriginLatencyClass, Quantization,
    RabitCacheLayout, RabitScan, ResidentColumnsSetting,
};

pub(super) fn keep_resident<S: IvfSubIndex + 'static, Q: Quantization>(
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
                || !scan.is_some_and(|s| s.cache_layout() == RabitCacheLayout::Planes)
                || std::env::var_os("LANCE_FILE_SINGLE_GET_RANGE").is_some()
                || !prefer_partition_reads(storage, partitions, block_size)
        }
    }
}

// Native sign and ex planes have a fixed, flat physical schema. Decline
// extensions and files where we cannot identify the actual code projection.
fn prefer_partition_reads<Q: Quantization>(
    storage: &IvfQuantizationStorage<Q>,
    partitions: usize,
    block_size: usize,
) -> bool {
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
    fragmented(
        ivf,
        &file.column_infos,
        &columns,
        file.num_rows,
        file.file_size(),
        block_size as u64,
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

// Conservative bounds for the standard reader. Check the sign and ex
// projections independently: a narrow sign read must not span ex codes.
const MAX_WASTE: u64 = 64 * 1024;
const CLOUD_GAP: u64 = 256 * 1024;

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
    let mut runs = 0;
    let mut nonempty = 0;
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
        for (id, info) in infos.iter().enumerate() {
            let mut left = u64::from(length);
            while left != 0 {
                let Some(page) = info.page_infos.get(cursors[id]) else {
                    return false;
                };
                if page.num_rows == 0
                    || page.num_rows > left
                    || (!columns[id].code && page.num_rows != u64::from(length))
                    || !matches!(&page.encoding, PageEncoding::Structural(enc) if matches!(enc.layout, Some(Layout::FullZipLayout(_) | Layout::MiniBlockLayout(_))))
                    || page.buffer_offsets_and_sizes.is_empty()
                    || page.buffer_offsets_and_sizes.len()
                        > MAX_BUFFERS_PER_PARTITION - buffers.len()
                    || page.buffer_offsets_and_sizes.len() > remaining
                {
                    return false;
                }
                left -= page.num_rows;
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
        }
        buffers.sort_unstable_by_key(|b| b.0);
        let mut whole = Span::default();
        let mut planes = [Span::default(), Span::default()];
        for &(start, end, col) in &buffers {
            if start < file_end
                || !whole.add(start, end, limit)
                || !planes[col.plane as usize].add(start, end, limit)
            {
                return false;
            }
            file_end = end;
            if !col.code {
                // Even a cloud burst may merge small gaps between requests.
                if small_end.is_none_or(|last| start - last > gap.max(CLOUD_GAP)) {
                    runs += 1;
                }
                small_end = Some(end);
            }
        }
    }
    next as u64 == rows
        && nonempty > 1
        && runs >= nonempty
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
            fragmented(ivf, infos, &columns, 8192, 32 * unit, gap)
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
}
