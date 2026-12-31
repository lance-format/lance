// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Transform of a Vector Input with partition IDs.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use arrow_array::Float32Array;
use arrow_array::types::{Float16Type, Float32Type, Float64Type, UInt32Type};
use arrow_array::{
    Array, ArrowPrimitiveType, FixedSizeListArray, RecordBatch, UInt32Array, cast::AsArray,
};
use arrow_schema::DataType;
use lance_table::utils::LanceIteratorExtension;
use tracing::instrument;

use lance_arrow::RecordBatchExt;
use lance_core::Result;
use lance_linalg::distance::dot::dot_distance_batch_into;
use lance_linalg::distance::l2::F32L2Kernel;
use lance_linalg::distance::{DistanceType, Dot};

use crate::vector::kmeans::compute_partitions_arrow_array_with_l2;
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
    index: OnceLock<Option<SimpleIndex>>,
    f32_l2: F32L2Kernel,
}

impl PartitionTransformer {
    pub fn new(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        input_column: impl AsRef<str>,
    ) -> Self {
        Self::new_with_l2(
            centroids,
            distance_type,
            input_column,
            F32L2Kernel::Standard,
        )
    }

    pub(super) fn new_with_l2(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        input_column: impl AsRef<str>,
        f32_l2: F32L2Kernel,
    ) -> Self {
        Self {
            centroids,
            distance_type,
            input_column: input_column.as_ref().to_owned(),
            output_column: PART_ID_COLUMN.to_owned(),
            with_distance: false,
            index: OnceLock::new(),
            f32_l2,
        }
    }

    fn simple_index(&self) -> Option<&SimpleIndex> {
        self.index
            .get_or_init(|| {
                let index = SimpleIndex::may_train_index_with_l2(
                    self.centroids.values().clone(),
                    self.centroids.value_length() as usize,
                    self.distance_type,
                    self.f32_l2,
                )
                .unwrap();
                tracing::debug!(
                    distance_type = ?self.distance_type,
                    num_centroids = self.centroids.len(),
                    dimension = self.centroids.value_length(),
                    uses_hnsw = index.is_some(),
                    "PartitionTransformer initialized assignment index"
                );
                index
            })
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn has_initialized_index(&self) -> bool {
        self.index.get().is_some()
    }

    pub fn with_distance(mut self, with_distance: bool) -> Self {
        self.with_distance = with_distance;
        self
    }

    fn dot_distances_to_chosen_partitions<T>(
        &self,
        fsl: &FixedSizeListArray,
        part_ids: &UInt32Array,
    ) -> Result<Vec<Option<f32>>>
    where
        T: ArrowPrimitiveType,
        T::Native: Dot,
    {
        let dim = self.centroids.value_length() as usize;
        let num_centroids = self.centroids.len();
        let vec_values = fsl.values().as_primitive::<T>().values();
        let centroid_values = self.centroids.values().as_primitive::<T>().values();
        let fsl_offset = fsl.offset();
        let centroid_offset = self.centroids.offset();
        let mut dists = Vec::with_capacity(fsl.len());
        let mut out = [0.0f32; 1];
        for (row, part_id) in part_ids.iter().enumerate() {
            if fsl.is_null(row) {
                dists.push(None);
                continue;
            }
            let Some(part_id) = part_id else {
                dists.push(None);
                continue;
            };
            // The ids can come from the caller (a precomputed partitions file
            // or shuffle buffers), so they are checked before indexing.
            let part_idx = part_id as usize;
            if part_idx >= num_centroids {
                return Err(lance_core::Error::invalid_input(format!(
                    "partition id {part_id} is out of range for {num_centroids} centroids"
                )));
            }
            let vec_start = (fsl_offset + row) * dim;
            let centroid_start = (centroid_offset + part_idx) * dim;
            dot_distance_batch_into(
                &vec_values[vec_start..vec_start + dim],
                &centroid_values[centroid_start..centroid_start + dim],
                dim,
                &mut out,
            );
            dists.push(Some(out[0]));
        }
        Ok(dists)
    }

    fn generic_distances_to_chosen_partitions(
        &self,
        fsl: &FixedSizeListArray,
        part_ids: &UInt32Array,
    ) -> Result<Vec<Option<f32>>> {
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
        Ok(dists)
    }

    fn uses_fast_dot_distances(&self, fsl: &FixedSizeListArray) -> bool {
        self.distance_type == DistanceType::Dot
            && self.centroids.value_length() > 0
            && fsl.value_length() == self.centroids.value_length()
            && fsl.value_type() == self.centroids.value_type()
            && self.centroids.null_count() == 0
            && fsl.values().null_count() == 0
            && self.centroids.values().null_count() == 0
            && matches!(
                fsl.value_type(),
                DataType::Float16 | DataType::Float32 | DataType::Float64
            )
    }

    fn with_distances_to_chosen_partitions(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let fsl = self.input_vectors(batch)?;
        let part_ids = batch
            .column_by_name(&self.output_column)
            .expect("checked by the caller")
            .as_primitive::<UInt32Type>();
        let dists = if self.uses_fast_dot_distances(fsl) {
            match fsl.value_type() {
                DataType::Float16 => {
                    self.dot_distances_to_chosen_partitions::<Float16Type>(fsl, part_ids)?
                }
                DataType::Float32 => {
                    self.dot_distances_to_chosen_partitions::<Float32Type>(fsl, part_ids)?
                }
                DataType::Float64 => {
                    self.dot_distances_to_chosen_partitions::<Float64Type>(fsl, part_ids)?
                }
                _ => unreachable!("checked by uses_fast_dot_distances"),
            }
        } else {
            self.generic_distances_to_chosen_partitions(fsl, part_ids)?
        };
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

        let (part_ids, dists) = match self.simple_index() {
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
            None => compute_partitions_arrow_array_with_l2(
                &self.centroids,
                fsl,
                self.distance_type,
                self.f32_l2,
            )?,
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

    use arrow_array::{ArrayRef, Int32Array, cast::AsArray, types::Float32Type};
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;

    const VECTOR_COLUMN: &str = "v";

    #[test]
    fn hnsw_build_assignment_uses_its_pair_reduction() {
        let mut centroid = [1.0; 128];
        centroid[0] = 4096.0;
        let query = [0.0; 128];
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(centroid.to_vec()), 128)
                .unwrap();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(query.to_vec()), 128)
                .unwrap();
        let batch =
            RecordBatch::try_from_iter([(VECTOR_COLUMN, Arc::new(vectors) as ArrayRef)]).unwrap();
        for kernel in [F32L2Kernel::FourAccumulators, F32L2Kernel::Standard] {
            let transform = PartitionTransformer::new_with_l2(
                centroids.clone(),
                DistanceType::L2,
                VECTOR_COLUMN,
                kernel,
            )
            .with_distance(true);
            let result = transform.transform(&batch).unwrap();
            let distances = result
                .column_by_name(CENTROID_DIST_COLUMN)
                .unwrap()
                .as_primitive::<Float32Type>();
            assert_eq!(
                distances.value(0).to_bits(),
                kernel.pair()(&centroid, &query).to_bits()
            );
        }
    }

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

    #[test]
    fn test_lazy_simple_index_skipped_when_part_ids_present() {
        // Preassigned PART_ID_COLUMN skips SimpleIndex initialization even when
        // centroids are large enough or small enough, and computes exact Dot
        // distances + overwrites LOSS_METADATA_KEY.
        let cents = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.0, 2.0, 3.0, 4.0]),
            2,
        )
        .unwrap();
        let vecs = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![2.0, 1.0, -1.0, 3.0, 0.5, 0.5]),
            2,
        )
        .unwrap();
        let part_ids = UInt32Array::from(vec![Some(0), Some(2), None]);
        let batch = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(vecs.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(part_ids) as ArrayRef),
        ])
        .unwrap()
        .add_metadata(LOSS_METADATA_KEY.to_owned(), "999999.0".to_owned())
        .unwrap();

        let dot_tf =
            PartitionTransformer::new(cents, DistanceType::Dot, VECTOR_COLUMN).with_distance(true);
        assert!(
            !dot_tf.has_initialized_index(),
            "SimpleIndex must be initialized lazily"
        );
        let out = dot_tf.transform(&batch).unwrap();
        assert!(
            !dot_tf.has_initialized_index(),
            "SimpleIndex must not initialize when PART_ID_COLUMN is already present"
        );

        let dists = out
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        // Row 0: 1 - (2*1 + 1*0) = -1.0
        // Row 1: 1 - (-1*3 + 3*4) = -8.0
        // Row 2: None
        assert_eq!(dists.value(0), -1.0);
        assert_eq!(dists.value(1), -8.0);
        assert!(dists.is_null(2));
        assert_eq!(loss_of(&out), -9.0);

        // When PART_ID_COLUMN is absent, SimpleIndex initializes on first transform.
        let unpart_batch =
            RecordBatch::try_from_iter([(VECTOR_COLUMN, Arc::new(vecs) as ArrayRef)]).unwrap();
        let _ = dot_tf.transform(&unpart_batch).unwrap();
        assert!(dot_tf.has_initialized_index());
    }

    #[test]
    fn test_dot_distances_to_chosen_partitions_bit_parity_and_slices() {
        use arrow::buffer::NullBuffer;
        use arrow_array::{Float16Array, Float64Array, Int8Array};
        use arrow_schema::Field;
        use half::f16;

        // Float32 with sliced vectors, sliced centroids, AND an outer-only list null
        // (values().null_count() == 0) so the optimized fast kernel actually runs.
        let full_cents = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![
                99.0, 99.0, // skipped by slice(1, 2)
                1.5, -2.5, // part 0
                0.25, 4.0, // part 1
            ]),
            2,
        )
        .unwrap();
        let sliced_cents = full_cents.slice(1, 2);
        let full_vecs = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            2,
            Arc::new(Float32Array::from(vec![
                88.0, 88.0, // skipped by slice(1, 3)
                3.0, -1.0, // row 0
                77.0, 77.0, // row 1 (outer list null, child values non-null)
                -2.0, 0.5, // row 2
            ])),
            Some(NullBuffer::from(vec![true, true, false, true])),
        )
        .unwrap();
        let sliced_vecs = full_vecs.slice(1, 3);
        assert_eq!(sliced_vecs.values().null_count(), 0);
        assert_eq!(sliced_vecs.null_count(), 1);
        let part_ids = UInt32Array::from(vec![Some(0), Some(1), Some(1)]);
        let batch = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(sliced_vecs.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(part_ids.clone()) as ArrayRef),
        ])
        .unwrap();
        let tf = PartitionTransformer::new(sliced_cents, DistanceType::Dot, VECTOR_COLUMN)
            .with_distance(true);
        assert!(
            tf.uses_fast_dot_distances(&sliced_vecs),
            "sliced Float32 with outer-only list null must execute fast Dot kernel"
        );
        let out = tf.transform(&batch).unwrap();
        let fast = out
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        let generic = tf
            .generic_distances_to_chosen_partitions(&sliced_vecs, &part_ids)
            .unwrap();
        for (row, expected) in generic.iter().enumerate() {
            match expected {
                Some(expected) => assert_eq!(fast.value(row).to_bits(), expected.to_bits()),
                None => assert!(fast.is_null(row)),
            }
        }

        // Child-null Float32 falls back to generic path and still matches bit-for-bit.
        let child_null_vecs = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vec![
                Some(vec![Some(3.0), Some(-1.0)]),
                None,
                Some(vec![Some(-2.0), Some(0.5)]),
            ],
            2,
        );
        assert!(child_null_vecs.values().null_count() > 0);
        assert!(!tf.uses_fast_dot_distances(&child_null_vecs));
        let child_null_batch = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(child_null_vecs.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(part_ids.clone()) as ArrayRef),
        ])
        .unwrap();
        let child_null_out = tf.transform(&child_null_batch).unwrap();
        let child_null_dists = child_null_out
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        let child_null_generic = tf
            .generic_distances_to_chosen_partitions(&child_null_vecs, &part_ids)
            .unwrap();
        for (row, expected) in child_null_generic.iter().enumerate() {
            match expected {
                Some(expected) => {
                    assert_eq!(child_null_dists.value(row).to_bits(), expected.to_bits())
                }
                None => assert!(child_null_dists.is_null(row)),
            }
        }

        // Sliced Float16 parity via fast kernel
        let cents_f16 = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![
                f16::from_f32(9.0),
                f16::from_f32(9.0),
                f16::from_f32(1.0),
                f16::from_f32(-0.5),
                f16::from_f32(0.25),
                f16::from_f32(2.0),
            ]),
            2,
        )
        .unwrap()
        .slice(1, 2);
        let vecs_f16 = FixedSizeListArray::try_new_from_values(
            Float16Array::from(vec![
                f16::from_f32(8.0),
                f16::from_f32(8.0),
                f16::from_f32(2.0),
                f16::from_f32(3.0),
                f16::from_f32(-1.5),
                f16::from_f32(0.5),
            ]),
            2,
        )
        .unwrap()
        .slice(1, 2);
        let pids_2 = UInt32Array::from(vec![Some(1), Some(0)]);
        let batch_f16 = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(vecs_f16.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(pids_2.clone()) as ArrayRef),
        ])
        .unwrap();
        let tf_f16 = PartitionTransformer::new(cents_f16, DistanceType::Dot, VECTOR_COLUMN)
            .with_distance(true);
        assert!(tf_f16.uses_fast_dot_distances(&vecs_f16));
        let out_f16 = tf_f16.transform(&batch_f16).unwrap();
        let fast_f16 = out_f16
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        let generic_f16 = tf_f16
            .generic_distances_to_chosen_partitions(&vecs_f16, &pids_2)
            .unwrap();
        for (row, expected) in generic_f16.iter().enumerate() {
            assert_eq!(fast_f16.value(row).to_bits(), expected.unwrap().to_bits());
        }

        // Sliced Float64 parity via fast kernel
        let cents_f64 = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![99.0, 99.0, 1.25, -0.75, 0.5, 3.0]),
            2,
        )
        .unwrap()
        .slice(1, 2);
        let vecs_f64 = FixedSizeListArray::try_new_from_values(
            Float64Array::from(vec![88.0, 88.0, 2.5, -1.0, 4.0, 0.25]),
            2,
        )
        .unwrap()
        .slice(1, 2);
        let batch_f64 = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(vecs_f64.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(pids_2.clone()) as ArrayRef),
        ])
        .unwrap();
        let tf_f64 = PartitionTransformer::new(cents_f64, DistanceType::Dot, VECTOR_COLUMN)
            .with_distance(true);
        assert!(tf_f64.uses_fast_dot_distances(&vecs_f64));
        let out_f64 = tf_f64.transform(&batch_f64).unwrap();
        let fast_f64 = out_f64
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        let generic_f64 = tf_f64
            .generic_distances_to_chosen_partitions(&vecs_f64, &pids_2)
            .unwrap();
        for (row, expected) in generic_f64.iter().enumerate() {
            assert_eq!(fast_f64.value(row).to_bits(), expected.unwrap().to_bits());
        }

        // Int8 fallback (centroid Float32 vs vector Int8)
        let cents_i8_f32 = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, -1.0, 0.5]),
            2,
        )
        .unwrap();
        let vecs_i8 =
            FixedSizeListArray::try_new_from_values(Int8Array::from(vec![2i8, 3, -4, 2]), 2)
                .unwrap();
        let batch_i8 = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(vecs_i8.clone()) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(pids_2.clone()) as ArrayRef),
        ])
        .unwrap();
        let tf_i8 = PartitionTransformer::new(cents_i8_f32, DistanceType::Dot, VECTOR_COLUMN)
            .with_distance(true);
        assert!(!tf_i8.uses_fast_dot_distances(&vecs_i8));
        let out_i8 = tf_i8.transform(&batch_i8).unwrap();
        let dist_i8 = out_i8
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<Float32Type>();
        let generic_i8 = tf_i8
            .generic_distances_to_chosen_partitions(&vecs_i8, &pids_2)
            .unwrap();
        for (row, expected) in generic_i8.iter().enumerate() {
            assert_eq!(dist_i8.value(row).to_bits(), expected.unwrap().to_bits());
        }

        // Out-of-range partition id error preserved
        let bad_pids = UInt32Array::from(vec![Some(99), Some(0)]);
        let bad_batch = RecordBatch::try_from_iter([
            (VECTOR_COLUMN, Arc::new(vecs_f64) as ArrayRef),
            (PART_ID_COLUMN, Arc::new(bad_pids) as ArrayRef),
        ])
        .unwrap();
        let err = tf_f64.transform(&bad_batch).unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
    }
}
