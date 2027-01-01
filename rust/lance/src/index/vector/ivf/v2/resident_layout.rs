// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Decide whether to defer small columns to ordinary partition reads. This
//! changes neither the query strategy nor the contents of an existing entry.

use std::any::Any;

use arrow_schema::DataType;
use lance_file::reader::SingleGetPartitionLayoutStats;
use lance_index::vector::bq::RQRotationType;
use lance_index::vector::bq::planes::plane_columns;
use lance_index::vector::bq::storage::{
    RABIT_BLOCKED_EX_CODE_COLUMN, RABIT_CODE_COLUMN, RabitQuantizationMetadata,
};

use super::{
    FlatIndex, IvfQuantizationStorage, IvfSubIndex, OriginLatencyClass, Quantization,
    RabitCacheLayout, RabitScan, ResidentColumnsSetting,
};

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
    if partitions != ivf.num_partitions()
        || fields.len() != plane_columns(0).len() + plane_columns(1).len()
        || file.column_infos.len() != fields.len()
    {
        return false;
    }

    let mut plane_cols: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut is_code = vec![false; fields.len()];
    for (id, field) in fields.iter().enumerate() {
        let Some(plane) = (0..=1).find(|&p| plane_columns(p).contains(&field.name.as_str())) else {
            return false;
        };
        if fields[..id].iter().any(|f| f.name == field.name) {
            return false;
        }
        plane_cols[plane as usize].push(id);
    }

    let Ok(codes) = storage.partition_codes_projection() else {
        return false;
    };
    if codes.column_indices.len() != 2 {
        return false;
    }
    for index in codes.column_indices {
        let Some(flag) = is_code.get_mut(index as usize) else {
            return false;
        };
        *flag = true;
    }

    let mut small_cols = Vec::with_capacity(fields.len().saturating_sub(2));
    for (id, (field, &code)) in fields.iter().zip(&is_code).enumerate() {
        let expected_code = matches!(
            field.name.as_str(),
            RABIT_CODE_COLUMN | RABIT_BLOCKED_EX_CODE_COLUMN
        );
        if code != expected_code {
            return false;
        }
        match (code, field.data_type()) {
            (true, DataType::FixedSizeList(item, n))
                if n > 0 && item.data_type() == &DataType::UInt8 => {}
            (false, DataType::UInt64 | DataType::Float32) => small_cols.push(id),
            _ => return false,
        }
    }

    let check_planes = scan.is_some_and(|s| s.cache_layout() == RabitCacheLayout::Planes);
    let sub_projections: [&[usize]; 2] = [&plane_cols[0], &plane_cols[1]];
    let active_sub_projections: &[&[usize]] = if check_planes {
        &sub_projections[..2]
    } else {
        &sub_projections[..1]
    };

    storage
        .reader()
        .single_get_partition_layout_stats(
            &ivf.offsets,
            &ivf.lengths,
            active_sub_projections,
            &small_cols,
            block_size as u64,
        )
        .is_some_and(should_defer_from_stats)
}

fn should_defer_from_stats(stats: SingleGetPartitionLayoutStats) -> bool {
    stats.nonempty_partitions > 1
        && stats.coalesceable_partitions.saturating_mul(10)
            >= stats.nonempty_partitions.saturating_mul(9)
        && stats.small_disk_partitions > 1
        && stats.small_column_runs >= stats.small_disk_partitions.div_ceil(2).max(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferral_quorum_handles_skew_and_inline_small_partitions() {
        // 9/10 coalesceable -> defers; 8/10 -> stays resident.
        assert!(should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 10,
            coalesceable_partitions: 9,
            small_disk_partitions: 10,
            small_column_runs: 10,
        }));
        assert!(!should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 10,
            coalesceable_partitions: 8,
            small_disk_partitions: 10,
            small_column_runs: 10,
        }));

        // 600 inline 1-row partitions (0 small-col disk buffers) + 400 fragmented
        // multi-row partitions -> small_disk_partitions = 400, runs = 400 >= 200 -> defers.
        assert!(should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 1000,
            coalesceable_partitions: 1000,
            small_disk_partitions: 400,
            small_column_runs: 400,
        }));

        // Entirely inline index (0 small-col disk buffers) stays resident (0 open GETs).
        assert!(!should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 10,
            coalesceable_partitions: 10,
            small_disk_partitions: 0,
            small_column_runs: 0,
        }));

        // Single small-col disk partition or single contiguous run stays resident.
        assert!(!should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 10,
            coalesceable_partitions: 10,
            small_disk_partitions: 1,
            small_column_runs: 1,
        }));
        assert!(!should_defer_from_stats(SingleGetPartitionLayoutStats {
            nonempty_partitions: 10,
            coalesceable_partitions: 10,
            small_disk_partitions: 10,
            small_column_runs: 1,
        }));
    }
}
