// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Transform of a Vector Input with partition IDs.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::Float32Array;
use arrow_array::{
    Array, FixedSizeListArray, RecordBatch, UInt32Array, cast::AsArray, types::UInt32Type,
};
use lance_table::utils::LanceIteratorExtension;
use tracing::instrument;

use lance_arrow::RecordBatchExt;
use lance_core::Result;
use lance_linalg::distance::DistanceType;

use crate::vector::kmeans::compute_partitions_arrow_array;
use crate::vector::transform::Transformer;
use crate::vector::utils::SimpleIndex;
use crate::vector::{CENTROID_DIST_COLUMN, CENTROID_DIST_FIELD, LOSS_METADATA_KEY, PART_ID_FIELD};

use super::PART_ID_COLUMN;

/// PartitionTransformer
///
/// It computes the partition ID for each row from the input batch,
/// and adds the partition ID as a new column to the batch,
/// and adds the loss as a metadata to the batch.
///
/// If the partition ID ("__ivf_part_id") column is already present in the Batch,
/// this transform is a Noop.
///
#[derive(Debug)]
pub struct PartitionTransformer {
    centroids: FixedSizeListArray,
    distance_type: DistanceType,
    input_column: String,
    output_column: String,
    with_distance: bool,
    index: Option<SimpleIndex>,
}

impl PartitionTransformer {
    pub fn new(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        input_column: impl AsRef<str>,
    ) -> Self {
        let index = SimpleIndex::may_train_index(
            centroids.values().clone(),
            centroids.value_length() as usize,
            distance_type,
        )
        .unwrap();

        Self {
            centroids,
            distance_type,
            input_column: input_column.as_ref().to_owned(),
            output_column: PART_ID_COLUMN.to_owned(),
            with_distance: false,
            index,
        }
    }

    pub fn with_distance(mut self, with_distance: bool) -> Self {
        self.with_distance = with_distance;
        self
    }

    fn with_distances_to_chosen_partitions(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let fsl = self.input_vectors(batch)?;
        let part_ids = batch
            .column_by_name(&self.output_column)
            .expect("checked by the caller")
            .as_primitive::<UInt32Type>();
        let num_centroids = self.centroids.len();
        let mut dists = Vec::with_capacity(fsl.len());
        for (vector, part_id) in fsl.iter().zip(part_ids.iter()) {
            let (Some(vector), Some(part_id)) = (vector, part_id) else {
                dists.push(None);
                continue;
            };
            // The ids can come from the caller (a precomputed partitions file
            // or shuffle buffers), so they are checked before indexing.
            if part_id as usize >= num_centroids {
                return Err(lance_core::Error::invalid_input(format!(
                    "partition id {part_id} is out of range for {num_centroids} centroids"
                )));
            }
            let centroid = self.centroids.slice(part_id as usize, 1);
            let dist = self.distance_type.batch(vector.as_ref(), &centroid)?;
            dists.push(Some(dist.value(0)));
        }
        let loss = dists
            .iter()
            .map(|d| d.unwrap_or_default() as f64)
            .sum::<f64>();
        let batch = batch.drop_column(CENTROID_DIST_COLUMN)?.try_with_column(
            CENTROID_DIST_FIELD.clone(),
            Arc::new(Float32Array::from(dists)),
        )?;
        Ok(batch.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
    }

    fn input_vectors<'a>(&self, batch: &'a RecordBatch) -> Result<&'a FixedSizeListArray> {
        let arr = batch.column_by_name(&self.input_column).ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionTransformer: column {} not found in the RecordBatch",
                self.input_column
            ))
        })?;
        arr.as_fixed_size_list_opt().ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionTransformer: column {} is not a FixedSizeListArray: {}",
                self.input_column,
                arr.data_type(),
            ))
        })
    }
}
impl Transformer for PartitionTransformer {
    #[instrument(name = "PartitionTransformer::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let has_part_ids = batch.column_by_name(&self.output_column).is_some();
        let needs_dists =
            self.with_distance && batch.column_by_name(CENTROID_DIST_COLUMN).is_none();
        if has_part_ids && !needs_dists {
            // If the output columns are already present, we don't need to compute it again.
            return Ok(batch.clone());
        }
        if has_part_ids {
            // The caller chose every row's partition (a join placing rows where
            // there is room): keep it and measure the distance to that centroid
            // rather than reassign the row to its nearest one.
            return self.with_distances_to_chosen_partitions(batch);
        }

        // clear the columns if any of them is present
        let batch = batch
            .drop_column(PART_ID_COLUMN)?
            .drop_column(CENTROID_DIST_COLUMN)?;
        let fsl = self.input_vectors(&batch)?;

        let (part_ids, dists) = match &self.index {
            Some(index) => {
                // One visited set for the batch: the HNSW's shared pool, taken
                // from and returned to on every search, is contended by every
                // thread transforming a batch.
                let mut visited = index.visited_generator();
                fsl.iter()
                    .map(|vec| match vec {
                        Some(v) => {
                            let (id, dist) = index.search(v, &mut visited)?;
                            Ok((Some(id), Some(dist)))
                        }
                        None => Ok((None, None)),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .unzip()
            }
            None => compute_partitions_arrow_array(&self.centroids, fsl, self.distance_type)?,
        };
        let loss = dists
            .iter()
            .map(|d| d.unwrap_or_default() as f64)
            .sum::<f64>();
        let part_ids = UInt32Array::from(part_ids);
        let mut batch = batch.try_with_column(PART_ID_FIELD.clone(), Arc::new(part_ids))?;
        if self.with_distance {
            let dists = Float32Array::from(dists);
            batch = batch.try_with_column(CENTROID_DIST_FIELD.clone(), Arc::new(dists))?;
        }
        Ok(batch.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
    }
}

#[derive(Debug)]
pub(super) struct PartitionFilter {
    /// The partition column name.
    column: String,
    /// The partition range to filter.
    partition_range: Range<u32>,
}

impl PartitionFilter {
    pub fn new(column: impl AsRef<str>, partition_range: Range<u32>) -> Self {
        Self {
            column: column.as_ref().to_owned(),
            partition_range,
        }
    }

    fn filter_row_ids(&self, partition_ids: &[u32]) -> Vec<u32> {
        partition_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &part_id)| {
                if self.partition_range.contains(&part_id) {
                    Some(idx as u32)
                } else {
                    None
                }
            })
            // in most cases, no partition will be filtered out.
            .exact_size(partition_ids.len())
            .collect()
    }
}

impl Transformer for PartitionFilter {
    #[instrument(name = "PartitionFilter::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        // TODO: use datafusion execute?
        let arr = batch.column_by_name(&self.column).ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionFilter: column {} not found in the RecordBatch",
                self.column
            ))
        })?;
        let part_ids = arr.as_primitive::<UInt32Type>();
        let indices = UInt32Array::from(self.filter_row_ids(part_ids.values()));
        Ok(batch.take(&indices)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Int32Array, cast::AsArray};
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    const VECTOR_COLUMN: &str = "v";

    /// Two centroids far enough apart that assignment is unambiguous regardless
    /// of accumulation precision.
    fn centroids() -> FixedSizeListArray {
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 0.0, 100.0, 100.0]), 2)
            .unwrap()
    }

    fn transformer() -> PartitionTransformer {
        PartitionTransformer::new(centroids(), DistanceType::L2, VECTOR_COLUMN)
    }

    fn vector_batch(vectors: Vec<Vec<f32>>) -> RecordBatch {
        let fsl = FixedSizeListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>(
            vectors.into_iter().map(|v| Some(v.into_iter().map(Some))),
            2,
        );
        let schema = Schema::new(vec![Field::new(
            VECTOR_COLUMN,
            fsl.data_type().clone(),
            true,
        )]);
        RecordBatch::try_new(schema.into(), vec![Arc::new(fsl)]).unwrap()
    }

    fn part_ids_of(batch: &RecordBatch) -> Vec<Option<u32>> {
        batch
            .column_by_name(PART_ID_COLUMN)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .iter()
            .collect()
    }

    fn loss_of(batch: &RecordBatch) -> f64 {
        batch
            .schema_ref()
            .metadata()
            .get(LOSS_METADATA_KEY)
            .expect("loss metadata should be attached")
            .parse()
            .unwrap()
    }

    /// A vector assigned to the wrong partition is never searched in the right
    /// one, so this is the assertion the whole file exists for.
    #[test]
    fn test_assigns_the_nearest_centroid() {
        let batch = vector_batch(vec![vec![1.0, -1.0], vec![99.0, 101.0], vec![2.0, 2.0]]);

        let output = transformer().transform(&batch).unwrap();

        assert_eq!(part_ids_of(&output), vec![Some(0), Some(1), Some(0)]);
        // The vector column survives untouched next to the new partition column.
        assert_eq!(
            output.column_by_name(VECTOR_COLUMN).unwrap(),
            batch.column_by_name(VECTOR_COLUMN).unwrap()
        );
    }

    /// The same past a million centroid values, where an approximate lookup
    /// over the centroids could stand in for the scan: on uniform 1024-d
    /// vectors, the hardest data for one, every vector still lands with a
    /// centroid nearest to it (up to rounding).
    #[test]
    fn test_assigns_the_nearest_centroid_of_a_million_centroid_values() {
        let (num_centroids, num_vectors, dim) = (1_000, 100, 1_024);
        let mut rng = SmallRng::seed_from_u64(42);
        let mut uniform =
            |len: usize| -> Vec<f32> { (0..len).map(|_| rng.random_range(-1.0f32..1.0)).collect() };
        let centroid_values = uniform(num_centroids * dim);
        let vector_values = uniform(num_vectors * dim);
        let distance = |vector: &[f32], centroid: usize| -> f64 {
            vector
                .iter()
                .zip(&centroid_values[centroid * dim..(centroid + 1) * dim])
                .map(|(x, c)| (*x as f64 - *c as f64).powi(2))
                .sum()
        };
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(centroid_values.clone()),
            dim as i32,
        )
        .unwrap();
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vector_values.clone()),
            dim as i32,
        )
        .unwrap();
        let schema = Schema::new(vec![Field::new(
            VECTOR_COLUMN,
            vectors.data_type().clone(),
            true,
        )]);
        let batch = RecordBatch::try_new(schema.into(), vec![Arc::new(vectors)]).unwrap();

        let output = PartitionTransformer::new(centroids, DistanceType::L2, VECTOR_COLUMN)
            .transform(&batch)
            .unwrap();

        for (row, part_id) in part_ids_of(&output).into_iter().enumerate() {
            let vector = &vector_values[row * dim..(row + 1) * dim];
            let nearest = (0..num_centroids)
                .map(|centroid| distance(vector, centroid))
                .fold(f64::INFINITY, f64::min);
            let assigned = distance(vector, part_id.unwrap() as usize);
            assert!(
                assigned <= nearest * (1.0 + 1e-5),
                "row {row}: assigned centroid at {assigned}, nearest at {nearest}"
            );
        }
    }

    /// Loss is the accumulated centroid distance and is read back by the
    /// shuffler, so it has to be attached even when nothing is off-centroid.
    #[test]
    fn test_loss_is_zero_when_vectors_sit_on_centroids() {
        let batch = vector_batch(vec![vec![0.0, 0.0], vec![100.0, 100.0]]);

        let output = transformer().transform(&batch).unwrap();

        assert_eq!(loss_of(&output), 0.0);
    }

    #[test]
    fn test_loss_accumulates_across_rows() {
        let batch = vector_batch(vec![vec![3.0, 4.0], vec![100.0, 100.0]]);

        let loss = loss_of(&transformer().transform(&batch).unwrap());

        assert!(
            loss > 0.0,
            "loss should reflect the off-centroid row: {loss}"
        );
    }

    #[test]
    fn test_centroid_distance_is_opt_in() {
        let batch = vector_batch(vec![vec![1.0, 1.0]]);

        let without = transformer().transform(&batch).unwrap();
        assert!(without.column_by_name(CENTROID_DIST_COLUMN).is_none());

        let with = transformer().with_distance(true).transform(&batch).unwrap();
        let dists = with
            .column_by_name(CENTROID_DIST_COLUMN)
            .expect("distance column requested")
            .as_primitive::<arrow_array::types::Float32Type>();
        assert_eq!(dists.len(), 1);
        assert!(dists.value(0) > 0.0);
    }

    /// Recomputing over an already-assigned batch would waste the work and could
    /// disagree with the ids the caller already wrote.
    #[test]
    fn test_keeps_chosen_partitions_and_measures_their_distance() {
        // A caller that chose partition 1 for a vector nearest to partition 0
        // gets the distance to partition 1, not a new assignment.
        let batch = vector_batch(vec![vec![1.0, 1.0]])
            .try_with_column(
                PART_ID_FIELD.clone(),
                Arc::new(UInt32Array::from(vec![1_u32])),
            )
            .unwrap();
        let output = transformer().with_distance(true).transform(&batch).unwrap();
        assert_eq!(part_ids_of(&output), vec![Some(1)]);
        let dists = output
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<arrow_array::types::Float32Type>();
        assert!((dists.value(0) - 99.0_f32 * 99.0 * 2.0).abs() < 1e-3);
        assert!((loss_of(&output) - 99.0_f64 * 99.0 * 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_rejects_a_chosen_partition_beyond_the_centroids() {
        let batch = vector_batch(vec![vec![1.0, 1.0]])
            .try_with_column(
                PART_ID_FIELD.clone(),
                Arc::new(UInt32Array::from(vec![5_u32])),
            )
            .unwrap();
        let error = transformer()
            .with_distance(true)
            .transform(&batch)
            .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("partition id 5 is out of range for 2 centroids"),
            "{error}"
        );
    }

    #[test]
    fn test_is_noop_when_partitions_already_present() {
        let assigned = transformer()
            .transform(&vector_batch(vec![vec![1.0, 1.0]]))
            .unwrap();

        let output = transformer().transform(&assigned).unwrap();

        assert_eq!(output, assigned);
    }

    /// Partitions present but distances missing is the one case that still has to
    /// recompute, otherwise `with_distance` silently returns a batch without the
    /// column it promised.
    #[test]
    fn test_recomputes_when_distance_requested_but_absent() {
        let assigned = transformer()
            .transform(&vector_batch(vec![vec![1.0, 1.0]]))
            .unwrap();
        assert!(assigned.column_by_name(CENTROID_DIST_COLUMN).is_none());

        let output = transformer()
            .with_distance(true)
            .transform(&assigned)
            .unwrap();

        assert!(output.column_by_name(CENTROID_DIST_COLUMN).is_some());
        assert_eq!(part_ids_of(&output), vec![Some(0)]);
    }

    #[test]
    fn test_reports_missing_vector_column() {
        let batch = RecordBatch::try_new(
            Schema::new(vec![Field::new("other", DataType::Int32, false)]).into(),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();

        let message = transformer().transform(&batch).unwrap_err().to_string();

        assert!(message.contains(VECTOR_COLUMN), "{message}");
        assert!(message.contains("not found"), "{message}");
    }

    #[test]
    fn test_reports_non_vector_column() {
        let batch = RecordBatch::try_new(
            Schema::new(vec![Field::new(VECTOR_COLUMN, DataType::Int32, false)]).into(),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();

        let message = transformer().transform(&batch).unwrap_err().to_string();

        assert!(message.contains("is not a FixedSizeListArray"), "{message}");
        assert!(message.contains("Int32"), "{message}");
    }

    fn partitioned_batch(part_ids: Vec<u32>, tags: Vec<i32>) -> RecordBatch {
        let schema = Schema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new("tag", DataType::Int32, false),
        ]);
        RecordBatch::try_new(
            schema.into(),
            vec![
                Arc::new(UInt32Array::from(part_ids)),
                Arc::new(Int32Array::from(tags)),
            ],
        )
        .unwrap()
    }

    /// A sharded build only writes the partitions in its own range. Keeping a row
    /// outside the range would put it in the wrong shard's file; dropping one
    /// inside it loses the vector from the index entirely.
    #[test]
    fn test_partition_filter_keeps_only_the_requested_range() {
        let batch = partitioned_batch(vec![0, 3, 1, 7, 2], vec![10, 13, 11, 17, 12]);

        let output = PartitionFilter::new(PART_ID_COLUMN, 1..3)
            .transform(&batch)
            .unwrap();

        let kept: Vec<u32> = output
            .column_by_name(PART_ID_COLUMN)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .values()
            .to_vec();
        assert_eq!(kept, vec![1, 2]);
        // The filter has to carry every other column along with it.
        let tags: Vec<i32> = output
            .column_by_name("tag")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .to_vec();
        assert_eq!(tags, vec![11, 12]);
    }

    #[test]
    fn test_partition_filter_can_keep_nothing() {
        let batch = partitioned_batch(vec![0, 5], vec![1, 2]);

        let output = PartitionFilter::new(PART_ID_COLUMN, 9..10)
            .transform(&batch)
            .unwrap();

        assert_eq!(output.num_rows(), 0);
        assert_eq!(output.schema(), batch.schema());
    }

    #[test]
    fn test_partition_filter_reports_missing_column() {
        let batch = partitioned_batch(vec![0], vec![1]);

        let message = PartitionFilter::new("absent", 0..1)
            .transform(&batch)
            .unwrap_err()
            .to_string();

        assert!(message.contains("absent"), "{message}");
    }
}
