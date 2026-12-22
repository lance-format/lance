// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use rayon::prelude::*;

use super::profile::{self, Work};

struct OwnerPartition {
    /// Prefix offsets into `rows`. Owner `i` owns `offsets[i]..offsets[i + 1]`.
    offsets: Vec<usize>,
    rows: Vec<usize>,
}

pub(super) struct MembershipOwnerIndex {
    /// Contiguous partitions in ascending input-row order.
    partitions: Vec<OwnerPartition>,
}

impl MembershipOwnerIndex {
    /// Group membership rows by centroid owner when the workload can amortize
    /// index construction. Each partition does a stable counting sort in parallel.
    pub(super) fn for_workload<N>(
        membership: &[Option<u32>],
        dimension: usize,
        k: usize,
        centroids_per_owner: usize,
        parallelism: usize,
    ) -> Option<Self> {
        let owner_count = k.div_ceil(centroids_per_owner);
        let builder_partitions = parallelism.min(owner_count).min(membership.len());
        if builder_partitions < 2 {
            return None;
        }

        let rows_per_partition = membership.len().div_ceil(builder_partitions);
        // Amortize the per-owner counting arrays in each partition.
        if rows_per_partition < owner_count.saturating_mul(4) {
            return None;
        }

        let membership_bytes = size_of::<Option<u32>>() as u128;
        let row_bytes = size_of::<usize>() as u128;
        let vector_bytes = dimension as u128 * size_of::<N>() as u128;
        // Rescanning reads one membership per owner. Indexing reads membership
        // twice during construction and once during accumulation, and writes
        // then reads each row number. Allow a 2x margin for indexing overhead
        // and require membership traffic to be material relative to vector reads.
        let rescan_bytes = owner_count as u128 * membership_bytes;
        let index_bytes = 3 * membership_bytes + 2 * row_bytes;
        if rescan_bytes < 2 * index_bytes || 2 * rescan_bytes < vector_bytes {
            return None;
        }

        let partitions = membership
            .par_chunks(rows_per_partition)
            .enumerate()
            .map(|(partition, memberships)| {
                let _busy = profile::work(Work::Update);
                let first_row = partition * rows_per_partition;
                let mut offsets = vec![0; owner_count + 1];
                for &cluster_id in memberships.iter().flatten() {
                    let cluster_id = cluster_id as usize;
                    if cluster_id < k {
                        offsets[cluster_id / centroids_per_owner + 1] += 1;
                    }
                }
                for owner in 0..owner_count {
                    offsets[owner + 1] += offsets[owner];
                }

                let mut next_offsets = offsets[..owner_count].to_vec();
                let mut rows = vec![0; offsets[owner_count]];
                for (row, cluster_id) in memberships.iter().enumerate() {
                    if let Some(cluster_id) = cluster_id.filter(|&id| (id as usize) < k) {
                        let owner = cluster_id as usize / centroids_per_owner;
                        rows[next_offsets[owner]] = first_row + row;
                        next_offsets[owner] += 1;
                    }
                }
                OwnerPartition { offsets, rows }
            })
            .collect();
        Some(Self { partitions })
    }

    /// Visit rows in the same order as the centroid owner's full input scan.
    pub(super) fn rows_for_owner(&self, owner: usize) -> impl Iterator<Item = usize> + '_ {
        self.partitions.iter().flat_map(move |partition| {
            partition.rows[partition.offsets[owner]..partition.offsets[owner + 1]]
                .iter()
                .copied()
        })
    }
}
