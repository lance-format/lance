// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_encoding::decoder::PageEncoding;
use lance_encoding::format::metadata::page_layout::Layout;
use lance_file::reader::CachedFileMetadata;
use lance_file::version::ConcreteFileVersion;
use lance_index::vector::ivf::storage::IvfModel;

use crate::{Error, Result};

/// Count the union of the page buffers owned by each IVF partition.
pub(super) fn file_partition_bytes(
    file: &CachedFileMetadata,
    ivf: &IvfModel,
    num_partitions: usize,
) -> Result<Option<Vec<u64>>> {
    // The structural writers record each page's length in top-level rows,
    // including pages of nested graph columns.
    if !matches!(
        file.version,
        ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
    ) {
        return Ok(None);
    }
    let partition_ends = partition_ends(ivf, num_partitions, file.num_rows)?;
    if file.num_rows > 0 && file.column_metadatas.is_empty() {
        return Err(Error::index(format!(
            "IVF file has {} rows but no columns",
            file.num_rows
        )));
    }

    // A column-wide dictionary or an out-of-line Blob payload has no
    // partition-owned extent in the page buffer descriptors.
    let mut is_attributable = !file.column_infos.iter().any(|column| {
        column
            .buffer_offsets_and_sizes
            .iter()
            .any(|&(_, size)| size > 0)
            || column.page_infos.iter().any(|page| {
                matches!(
                    &page.encoding,
                    PageEncoding::Structural(layout)
                        if matches!(layout.layout, Some(Layout::BlobLayout(_)))
                )
            })
    });

    let mut ranges = Vec::new();
    for (column_id, column) in file.column_metadatas.iter().enumerate() {
        if column.buffer_offsets.len() != column.buffer_sizes.len() {
            return Err(Error::index(format!(
                "column {column_id} has {} buffer offsets and {} sizes",
                column.buffer_offsets.len(),
                column.buffer_sizes.len()
            )));
        }
        let mut row = 0u64;
        let mut partition_id = 0;
        for page in &column.pages {
            let end_row = row
                .checked_add(page.length)
                .filter(|end| *end <= file.num_rows)
                .ok_or_else(|| {
                    Error::index(format!(
                        "column {column_id} page of {} rows at {row} exceeds {} file rows",
                        page.length, file.num_rows
                    ))
                })?;
            while partition_ends
                .get(partition_id)
                .is_some_and(|&end| end <= row)
            {
                partition_id += 1;
            }
            if page.buffer_offsets.len() != page.buffer_sizes.len() {
                return Err(Error::index(format!(
                    "column {column_id} page at row {row} has {} buffer offsets and {} sizes",
                    page.buffer_offsets.len(),
                    page.buffer_sizes.len()
                )));
            }
            let has_owner = row != end_row
                && partition_ends
                    .get(partition_id)
                    .is_some_and(|&end| end_row <= end);
            for (&start, &size) in page.buffer_offsets.iter().zip(&page.buffer_sizes) {
                if size == 0 {
                    continue;
                }
                let end = start.checked_add(size).ok_or_else(|| {
                    Error::index(format!(
                        "column {column_id} page buffer offset {start} plus size {size} exceeds u64"
                    ))
                })?;
                is_attributable &= has_owner;
                ranges.push((start, end, partition_id));
            }
            row = end_row;
        }
        if row != file.num_rows {
            return Err(Error::index(format!(
                "column {column_id} has {row} rows but the IVF file has {}",
                file.num_rows
            )));
        }
    }

    // Global buffers can be written before the final data pages are flushed.
    // The schema begins the metadata tail, so check both its boundary and all
    // earlier global buffers before summing the sorted page buffer ranges.
    // FileReader has already validated the global buffer ranges.
    let schema_start = file.file_size_bytes - file.num_footer_bytes;
    let mut globals = file
        .file_buffers
        .iter()
        .skip(1)
        .filter(|buffer| buffer.size > 0)
        .map(|buffer| (buffer.position, buffer.position + buffer.size))
        .collect::<Vec<_>>();
    globals.sort_unstable();
    let mut globals = globals.into_iter().peekable();
    ranges.sort_unstable();
    let mut counts = vec![0; num_partitions];
    let mut covered_end = 0;
    let mut owner = None;
    for (start, end, partition_id) in ranges {
        while globals
            .peek()
            .is_some_and(|&(_, global_end)| global_end <= start)
        {
            globals.next();
        }
        if end > schema_start
            || globals
                .peek()
                .is_some_and(|&(global_start, _)| global_start < end)
        {
            return Err(Error::index(format!(
                "IVF page buffer {start}..{end} overlaps file-wide metadata"
            )));
        }
        if start < covered_end && owner != Some(partition_id) {
            is_attributable = false;
        }
        if end > covered_end {
            if let Some(count) = counts.get_mut(partition_id) {
                // Disjoint ranges sum to at most the file's length.
                *count += end - start.max(covered_end);
            }
            covered_end = end;
            owner = Some(partition_id);
        }
    }
    Ok(is_attributable.then_some(counts))
}

fn partition_ends(ivf: &IvfModel, num_partitions: usize, num_rows: u64) -> Result<Vec<u64>> {
    if ivf.offsets.len() != num_partitions || ivf.lengths.len() != num_partitions {
        return Err(Error::index(format!(
            "expected {num_partitions} IVF partitions, found {} offsets and {} lengths",
            ivf.offsets.len(),
            ivf.lengths.len()
        )));
    }
    let mut ends = Vec::with_capacity(num_partitions);
    let mut end = 0u64;
    for (id, (&offset, &length)) in ivf.offsets.iter().zip(&ivf.lengths).enumerate() {
        if offset as u64 != end || u64::from(length) > num_rows.saturating_sub(end) {
            return Err(Error::index(format!(
                "IVF partition {id} has offset {offset} and length {length}, expected offset {end} within {num_rows} rows"
            )));
        }
        end += u64::from(length);
        ends.push(end);
    }
    if end != num_rows {
        return Err(Error::index(format!(
            "IVF partitions cover {end} of {num_rows} file rows"
        )));
    }
    Ok(ends)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_file::format::pbfile::{ColumnMetadata, column_metadata::Page};
    use lance_file::reader::BufferDescriptor;

    #[test]
    fn test_ivf_partition_bytes_extents() {
        let mut ivf = IvfModel::empty();
        for rows in [2, 0, 3] {
            ivf.add_partition(rows);
        }
        let page = |length, offsets, sizes| Page {
            length,
            buffer_offsets: offsets,
            buffer_sizes: sizes,
            ..Default::default()
        };
        let mut file = CachedFileMetadata {
            file_schema: Default::default(),
            column_metadatas: vec![
                ColumnMetadata {
                    pages: vec![page(2, vec![0, 8], vec![12, 8]), page(3, vec![40], vec![7])],
                    ..Default::default()
                },
                ColumnMetadata {
                    pages: vec![page(2, vec![18], vec![3]), page(3, vec![50], vec![2])],
                    ..Default::default()
                },
            ],
            column_infos: Vec::new(),
            num_rows: 5,
            file_buffers: vec![
                BufferDescriptor {
                    position: 60,
                    size: 9,
                },
                BufferDescriptor {
                    position: 30,
                    size: 4,
                },
            ],
            num_data_bytes: 56,
            num_column_metadata_bytes: 8,
            num_global_buffer_bytes: 13,
            num_footer_bytes: 50,
            major_version: 2,
            minor_version: 2,
            version: ConcreteFileVersion::V2_2,
            file_size_bytes: 110,
            retained_global_buffers: Default::default(),
        };
        // Partition zero owns 0..16 (two overlapping buffers) and 18..21.
        assert_eq!(
            file_partition_bytes(&file, &ivf, 3).unwrap(),
            Some(vec![19, 0, 9])
        );

        // A shared page, or a buffer alias owned by a different partition,
        // makes the whole result unavailable.
        file.column_metadatas[1].pages = vec![page(5, vec![50], vec![2])];
        assert_eq!(file_partition_bytes(&file, &ivf, 3).unwrap(), None);
        file.column_metadatas[1].pages =
            vec![page(2, vec![18], vec![3]), page(3, vec![20], vec![2])];
        assert_eq!(file_partition_bytes(&file, &ivf, 3).unwrap(), None);

        file.column_metadatas[1].pages[1].buffer_offsets[0] = 32;
        let error = file_partition_bytes(&file, &ivf, 3).unwrap_err();
        assert!(matches!(error, Error::Index { .. }));
        assert!(
            error
                .to_string()
                .contains("32..34 overlaps file-wide metadata")
        );
    }
}
