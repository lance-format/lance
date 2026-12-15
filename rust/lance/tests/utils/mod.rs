// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int32Array, RecordBatch};
use futures::FutureExt;
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance::{
    Dataset,
    dataset::{InsertBuilder, WriteParams},
};
use lance_index::scalar::{InvertedIndexParams, ScalarIndexParams};
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::{IndexParams, IndexType};
use lance_linalg::distance::{DistanceType, MetricType};

#[derive(Clone, Copy, Debug)]
pub enum Fragmentation {
    /// All data in a single file.
    SingleFragment,
    /// Data is spread across multiple fragments, one file per fragment.
    MultiFragment,
}

#[derive(Clone, Copy, Debug)]
pub enum DeletionState {
    /// No deletions are applied.
    NoDeletions,
    /// Delete odd rows.
    DeleteOdd,
    /// Delete even rows.
    DeleteEven,
}

const DATASET_STATES: [(Fragmentation, DeletionState); 6] = [
    (Fragmentation::SingleFragment, DeletionState::NoDeletions),
    (Fragmentation::SingleFragment, DeletionState::DeleteOdd),
    (Fragmentation::SingleFragment, DeletionState::DeleteEven),
    (Fragmentation::MultiFragment, DeletionState::NoDeletions),
    (Fragmentation::MultiFragment, DeletionState::DeleteOdd),
    (Fragmentation::MultiFragment, DeletionState::DeleteEven),
];

/// Number of data files a `MultiFragment` dataset is split into.
const MULTI_FRAGMENT_FILES: usize = 4;

pub struct DatasetTestCases {
    original: RecordBatch,
    index_options: Vec<(String, Vec<Option<IndexType>>)>,
    inverted_index_params: HashMap<String, InvertedIndexParams>,
    shard: Option<(usize, usize)>,
}

impl DatasetTestCases {
    pub fn from_data(original: RecordBatch) -> Self {
        Self {
            original,
            index_options: Vec::new(),
            inverted_index_params: HashMap::new(),
            shard: None,
        }
    }

    /// Run only a share of the fragmentation × deletion states for each index
    /// combination: combination `k` runs state `s` only when
    /// `(k + s) % num_shards == shard`.
    ///
    /// Shards `0..num_shards` with the same index combinations together still
    /// run every combination against every state, so splitting a matrix axis
    /// that is independent of fragmentation and deletion (such as the value
    /// type) into shards keeps that axis paired with every index while covering
    /// each index × state once instead of once per shard. Every combination
    /// still runs on at least one state, and each shard sees every state across
    /// its combinations as long as there are enough of them.
    pub fn with_shard(mut self, shard: usize, num_shards: usize) -> Self {
        assert!(
            (1..=DATASET_STATES.len()).contains(&num_shards) && shard < num_shards,
            "shard {shard} of {num_shards} must leave every index combination at least one of the {} states",
            DATASET_STATES.len()
        );
        self.shard = Some((shard, num_shards));
        self
    }

    fn runs_state(&self, combination: usize, state: usize) -> bool {
        self.shard
            .is_none_or(|(shard, num_shards)| (combination + state) % num_shards == shard)
    }

    pub fn with_index_types(
        mut self,
        column: impl Into<String>,
        index_types: impl IntoIterator<Item = Option<IndexType>>,
    ) -> Self {
        self.index_options
            .push((column.into(), index_types.into_iter().collect()));
        self
    }

    pub fn with_index_types_and_inverted_index_params(
        mut self,
        column: impl Into<String>,
        index_types: impl IntoIterator<Item = Option<IndexType>>,
        inverted_params: InvertedIndexParams,
    ) -> Self {
        let column = column.into();
        self.index_options
            .push((column.clone(), index_types.into_iter().collect()));
        self.inverted_index_params.insert(column, inverted_params);
        self
    }

    fn generate_index_combinations(&self) -> Vec<Vec<(&str, IndexType)>> {
        if self.index_options.is_empty() {
            return vec![vec![]];
        }

        fn generate_recursive<'a>(
            options: &'a [(String, Vec<Option<IndexType>>)],
            current_idx: usize,
            current_combination: Vec<(&'a str, IndexType)>,
            results: &mut Vec<Vec<(&'a str, IndexType)>>,
        ) {
            if current_idx == options.len() {
                results.push(current_combination);
                return;
            }

            let (column, index_types) = &options[current_idx];

            // Try each index type for this column (including None)
            for index_type_opt in index_types {
                let mut next_combination = current_combination.clone();
                if let Some(index_type) = index_type_opt {
                    next_combination.push((column.as_str(), *index_type));
                }
                generate_recursive(options, current_idx + 1, next_combination, results);
            }
        }

        let mut results = Vec::new();
        generate_recursive(&self.index_options, 0, Vec::new(), &mut results);
        results
    }

    pub async fn run<F, Fut>(self, test_fn: F) -> Fut::Output
    where
        F: Fn(Dataset, RecordBatch) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let index_combinations = self.generate_index_combinations();
        for (state_idx, &(fragmentation, deletion)) in DATASET_STATES.iter().enumerate() {
            for (combination_idx, indices) in index_combinations.iter().enumerate() {
                if !self.runs_state(combination_idx, state_idx) {
                    continue;
                }
                let ds = build_dataset(
                    self.original.clone(),
                    fragmentation,
                    deletion,
                    indices,
                    &self.inverted_index_params,
                )
                .await;
                let context = format!(
                    "fragmentation: {:?}, deletion: {:?}, index: {:?}, inverted_index_params: {:?}",
                    fragmentation, deletion, indices, self.inverted_index_params
                );
                // Catch unwind so we can add test context to the panic.
                AssertUnwindSafe(test_fn(ds, self.original.clone()))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| panic!("Test failed for {}", context));
            }
        }
    }
}

/// Create an in-memory dataset with the given state and data.
///
/// The data in dataset will exactly match the `original` batch. (Extra rows are
/// created for the deleted rows created by `DeletionState`.)
async fn build_dataset(
    original: RecordBatch,
    fragmentation: Fragmentation,
    deletion: DeletionState,
    indices: &[(&str, IndexType)],
    inverted_index_params: &HashMap<String, InvertedIndexParams>,
) -> Dataset {
    let data_to_write = fill_deleted_rows(&original, deletion);

    // A handful of files is enough to exercise multi-fragment scans and indices;
    // one file per few rows made writing the dataset dominate the test time.
    let max_rows_per_file = if let Fragmentation::MultiFragment = fragmentation {
        data_to_write.num_rows().div_ceil(MULTI_FRAGMENT_FILES)
    } else {
        1_000_000
    };

    let mut ds = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            max_rows_per_file,
            ..Default::default()
        })
        .execute(vec![data_to_write])
        .await
        .expect("Failed to create test dataset");

    ds.delete("id = -1")
        .await
        .expect("Failed to delete filler rows (id = -1)");

    assert_eq!(ds.count_rows(None).await.unwrap(), original.num_rows());
    if let Fragmentation::MultiFragment = fragmentation {
        assert!(
            ds.fragments().len() > 1,
            "MultiFragment should write more than one fragment, got {}",
            ds.fragments().len()
        );
        if !matches!(deletion, DeletionState::NoDeletions) {
            let fragments_with_deletions = ds
                .fragments()
                .iter()
                .filter(|fragment| fragment.deletion_file.is_some())
                .count();
            assert!(
                fragments_with_deletions > 1,
                "deletions should land in more than one fragment, got {fragments_with_deletions}"
            );
        }
    }

    for (column, index_type) in indices.iter() {
        // TODO: when possible, make indices cover a portion of rows and not be
        // aligned between indices.

        // Index parameters are chosen to make search results deterministic for small
        // test datasets, not for production use.
        let index_params: Box<dyn IndexParams> = match index_type {
            IndexType::BTree
            | IndexType::Bitmap
            | IndexType::LabelList
            | IndexType::NGram
            | IndexType::ZoneMap
            | IndexType::BloomFilter => Box::new(ScalarIndexParams::for_builtin(
                (*index_type).try_into().unwrap(),
            )),
            IndexType::Inverted => inverted_index_params
                .get(*column)
                .map(|params| Box::new(params.clone()) as Box<dyn IndexParams>)
                .unwrap_or_else(|| {
                    Box::new(ScalarIndexParams::for_builtin(
                        (*index_type).try_into().unwrap(),
                    ))
                }),
            IndexType::IvfFlat => {
                // Use a small number of partitions for testing
                Box::new(VectorIndexParams::ivf_flat(2, MetricType::L2))
            }
            IndexType::IvfPq => {
                // Simple PQ params for testing
                Box::new(VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 10))
            }
            IndexType::IvfSq => Box::new(VectorIndexParams::with_ivf_sq_params(
                DistanceType::L2,
                IvfBuildParams::new(2),
                SQBuildParams::default(),
            )),
            IndexType::IvfHnswFlat => Box::new(VectorIndexParams::with_ivf_flat_params(
                DistanceType::L2,
                IvfBuildParams::new(2),
            )),
            IndexType::IvfHnswPq => Box::new(VectorIndexParams::with_ivf_hnsw_pq_params(
                DistanceType::L2,
                IvfBuildParams::new(2),
                HnswBuildParams::default().ef_construction(200),
                PQBuildParams::new(2, 8),
            )),
            IndexType::IvfHnswSq => Box::new(VectorIndexParams::with_ivf_hnsw_sq_params(
                DistanceType::L2,
                IvfBuildParams::new(2),
                HnswBuildParams::default().ef_construction(200),
                SQBuildParams::default(),
            )),
            _ => {
                // For other index types, use default scalar params
                Box::new(ScalarIndexParams::default())
            }
        };

        ds.create_index_builder(&[column], *index_type, index_params.as_ref())
            .await
            .unwrap_or_else(|e| {
                panic!(
                    "Failed to create index on column '{}' with type {:?}: {}",
                    column, index_type, e
                )
            });
    }

    ds
}

/// Insert filler rows into a record batch such that applying deletions to the
/// output will yield the input. For example, given the `deletions: DeletionState::DeleteOdd`
/// and the table:
///
/// ```
/// id | value
///  1 |   "a"
///  2 |   "b"
/// ```
///
/// Produce:
///
/// ```
/// id | value
/// -1 |   "a" (filler row)
///  1 |   "a"
/// -1 |   "a"
///  2 |   "b"
/// ```
///
/// The filler row will have the same values as the original row, but with a special
/// identifier (e.g., -1) to indicate that it is a filler row.
fn fill_deleted_rows(batch: &RecordBatch, deletions: DeletionState) -> RecordBatch {
    // Early return for no deletions
    if let DeletionState::NoDeletions = deletions {
        return batch.clone();
    }

    // Create a filler batch by taking the first row and replacing id with -1
    let schema = batch.schema();
    let mut filler_columns: Vec<ArrayRef> = Vec::new();

    for (i, field) in schema.fields().iter().enumerate() {
        if field.name() == "id" {
            // Create an array with a single -1 value
            filler_columns.push(Arc::new(Int32Array::from(vec![-1])));
        } else {
            // Take the first value from the original column
            let original_column = batch.column(i);
            let sliced = original_column.slice(0, 1);
            filler_columns.push(sliced);
        }
    }

    let filler_batch = RecordBatch::try_new(schema.clone(), filler_columns).unwrap();

    // Create an array of filler batches, one for each row that will be deleted
    let num_rows = batch.num_rows();
    let filler_batches = vec![filler_batch; num_rows];

    // Concatenate all filler batches into one
    let all_fillers = arrow_select::concat::concat_batches(&schema, &filler_batches).unwrap();

    // Create indices for interleaving based on the deletion pattern
    // Format: (batch_index, row_index) where batch_index 0 = original, 1 = fillers
    let mut indices: Vec<(usize, usize)> = Vec::new();

    match deletions {
        DeletionState::DeleteOdd => {
            // Pattern: filler, original[0], filler, original[1], ...
            for i in 0..num_rows {
                indices.push((1, i)); // filler batch, row i
                indices.push((0, i)); // original batch, row i
            }
        }
        DeletionState::DeleteEven => {
            // Pattern: original[0], filler, original[1], filler, ...
            for i in 0..num_rows {
                indices.push((0, i)); // original batch, row i
                indices.push((1, i)); // filler batch, row i
            }
        }
        DeletionState::NoDeletions => unreachable!(),
    }

    // Use interleave to reorder according to our indices
    arrow::compute::interleave_record_batch(&[batch, &all_fillers], &indices).unwrap()
}

#[cfg(test)]
mod tests {
    use arrow_array::record_batch;
    use rstest::rstest;

    use super::*;

    /// Sharding must keep every index combination × state exactly once across
    /// the shards and give every combination a state within each shard.
    #[rstest]
    fn test_shards_partition_index_combinations_and_states(
        #[values(1, 2, 3, 4, 5, 6)] num_shards: usize,
        #[values(1, 3, 5)] num_combinations: usize,
    ) {
        let batch = record_batch!(("id", Int32, [0])).unwrap();
        let mut runs = vec![vec![0; DATASET_STATES.len()]; num_combinations];
        for shard in 0..num_shards {
            let cases = DatasetTestCases::from_data(batch.clone()).with_shard(shard, num_shards);
            for (combination, states) in runs.iter_mut().enumerate() {
                let mut ran_any = false;
                for (state, count) in states.iter_mut().enumerate() {
                    if cases.runs_state(combination, state) {
                        *count += 1;
                        ran_any = true;
                    }
                }
                assert!(ran_any, "shard {shard} skips combination {combination}");
            }
        }
        assert!(runs.iter().flatten().all(|&count| count == 1), "{runs:?}");
    }

    #[rstest]
    #[case::no_columns(vec![], vec![vec![]])]
    #[case::unindexed_only(vec![("value", vec![None])], vec![vec![]])]
    #[case::mixed(
        vec![("value", vec![None, Some(IndexType::Bitmap)])],
        vec![vec![], vec![("value", IndexType::Bitmap)]],
    )]
    #[case::multiple_columns(
        vec![
            ("value", vec![None, Some(IndexType::Bitmap)]),
            ("other", vec![None, Some(IndexType::BTree)]),
        ],
        vec![
            vec![],
            vec![("other", IndexType::BTree)],
            vec![("value", IndexType::Bitmap)],
            vec![("value", IndexType::Bitmap), ("other", IndexType::BTree)],
        ],
    )]
    #[case::indexed_only(
        vec![("value", vec![Some(IndexType::Bitmap), Some(IndexType::BTree)])],
        vec![vec![("value", IndexType::Bitmap)], vec![("value", IndexType::BTree)]],
    )]
    fn test_generate_index_combinations(
        #[case] index_options: Vec<(&str, Vec<Option<IndexType>>)>,
        #[case] expected: Vec<Vec<(&str, IndexType)>>,
    ) {
        let batch = record_batch!(("id", Int32, [0])).unwrap();
        let mut cases = DatasetTestCases::from_data(batch);
        for (column, index_types) in index_options {
            cases = cases.with_index_types(column, index_types);
        }
        assert_eq!(cases.generate_index_combinations(), expected);
    }
}
