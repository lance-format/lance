// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Build IVF model

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt32Type, UInt64Type};
use arrow_array::{Array, FixedSizeListArray, UInt32Array, UInt64Array};
use futures::TryStreamExt;
use object_store::path::Path;

use lance_core::error::{Error, Result};

use crate::vector::kmeans::KMeansAlgorithm;
use lance_io::stream::RecordBatchStream;
use lance_linalg::distance::DistanceType;

/// Parameters to build IVF partitions
#[derive(Debug, Clone)]
pub struct IvfBuildParams {
    /// Deprecated: use `target_partition_size` instead.
    /// Number of partitions to build.
    pub num_partitions: Option<usize>,

    /// Target partition size.
    /// If set, the number of partitions will be computed based on the target partition size.
    /// Otherwise, the `target_partition_size` will be set by index type.
    pub target_partition_size: Option<usize>,

    // ---- kmeans parameters
    /// Max number of iterations to train kmeans.
    pub max_iters: usize,

    /// Use provided IVF centroids.
    pub centroids: Option<Arc<FixedSizeListArray>>,

    /// Retrain centroids.
    /// If true, the centroids will be retrained based on provided `centroids`.
    pub retrain: bool,

    pub sample_rate: usize,

    /// Optional per-step sample rate for streaming IVF kmeans training.
    ///
    /// When set, IVF training loads at most `num_partitions * streaming_sample_rate`
    /// vectors at a time. For `num_partitions > 256`, each chunk is compressed into
    /// a weighted coreset and final centroids are trained with weighted hierarchical
    /// kmeans over the coreset. The coreset budget is also bounded by this rate by
    /// default so large partition counts can control peak memory by lowering
    /// `streaming_sample_rate`. The total number of sampled vectors remains bounded
    /// by `num_partitions * sample_rate`.
    pub streaming_sample_rate: Option<usize>,

    /// Optional coreset rate for streaming IVF kmeans training.
    ///
    /// When set, the final weighted coreset budget is
    /// `num_partitions * streaming_coreset_rate`, independent of
    /// `streaming_sample_rate`. The streaming chunk size is still controlled by
    /// `streaming_sample_rate`.
    pub streaming_coreset_rate: Option<usize>,

    /// Number of extra streaming Lloyd refinement passes to run after streaming
    /// coreset training.
    ///
    /// Each pass reuses the same sampled vectors and only loads
    /// `num_partitions * streaming_sample_rate` raw vectors at a time.  This is
    /// experimental and defaults to 0 to preserve existing behavior.
    pub streaming_refine_passes: usize,

    /// The clustering each node of hierarchical k-means runs when IVF trains
    /// more than 256 partitions from a sample. When unset, the L2 and cosine
    /// metrics use [`KMeansAlgorithm::EMeans`] and every other metric uses
    /// [`KMeansAlgorithm::Lloyd`], see [`Self::resolve_kmeans_algorithm`].
    ///
    /// e-means supports only the L2 and cosine metrics. An index build with
    /// another metric rejects it, even when supplied [`Self::centroids`] skip
    /// training. Its nodes train for
    /// [`EMeansParams::epochs`](crate::vector::kmeans::emeans::EMeansParams::epochs)
    /// and ignore [`Self::max_iters`], which bounds only Lloyd. Training 256 or
    /// fewer partitions, streaming training and retraining from supplied
    /// [`Self::centroids`] always run Lloyd.
    pub kmeans_algorithm: Option<KMeansAlgorithm>,

    /// Precomputed partitions file (row_id -> partition_id)
    /// mutually exclusive with `precomputed_shuffle_buffers`
    /// requires `centroids` to be set and `retrain` to be false
    pub precomputed_partitions_file: Option<String>,

    /// Precomputed shuffle buffers (row_id -> partition_id, pq_code)
    /// mutually exclusive with `precomputed_partitions_file`
    /// requires `centroids` to be set and `retrain` to be false
    ///
    /// The input is expected to be (/dir/to/buffers, [buffer1.lance, buffer2.lance, ...])
    pub precomputed_shuffle_buffers: Option<(Path, Vec<String>)>,

    /// URI of an encoded partition artifact for a whole-dataset V3 IVF_PQ build.
    ///
    /// Build the artifact from the same checked-out dataset snapshot and vector
    /// column that will be indexed. Use the `_rowid` values returned by that
    /// scan and emit one entry per eligible vector, skipping null and non-finite
    /// vectors. A multivector row can contribute several entries with the same ID.
    /// Finalize with the same distance metric, IVF centroids, and PQ codebook
    /// used by the producer, with `retrain` set to false.
    ///
    /// Supply codes in row-major order, before Lance transposes them. With
    /// 4-bit PQ, each byte packs two codeword IDs in sub-vector order. The low
    /// nibble holds the even-indexed sub-vector and the high nibble holds the
    /// following odd-indexed sub-vector, using zero-based indices.
    ///
    /// This is mutually exclusive with `precomputed_partitions_file` and
    /// `precomputed_shuffle_buffers`. When absent, the build uses the ordinary
    /// shuffle inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_array::{Array, FixedSizeListArray};
    /// # use lance_index::vector::ivf::IvfBuildParams;
    /// # fn example(centroids: Arc<FixedSizeListArray>) -> lance_core::Result<IvfBuildParams> {
    /// let mut ivf = IvfBuildParams::try_with_centroids(centroids.len(), centroids)?;
    /// ivf.precomputed_partition_artifact_uri = Some("/scratch/ivf-artifact".to_owned());
    /// # Ok(ivf)
    /// # }
    /// ```
    pub precomputed_partition_artifact_uri: Option<String>,

    pub shuffle_partition_batches: usize,

    pub shuffle_partition_concurrency: usize,

    /// Storage options used to load precomputed partitions or a partition artifact.
    pub storage_options: Option<HashMap<String, String>>,

    /// Number of storage batches whose page writes the merge step may leave pending while the
    /// next batches are encoded. 0 (the default) writes each batch before starting the next.
    /// A deeper pipeline holds roughly this many partitions of encoded pages in memory.
    /// Used by single-node builds only.
    pub merge_write_pipeline_depth: usize,
}

impl Default for IvfBuildParams {
    fn default() -> Self {
        Self {
            num_partitions: None,
            target_partition_size: None,
            max_iters: 50,
            centroids: None,
            retrain: false,
            sample_rate: 256, // See faiss
            streaming_sample_rate: None,
            streaming_coreset_rate: None,
            streaming_refine_passes: 0,
            kmeans_algorithm: None,
            precomputed_partitions_file: None,
            precomputed_shuffle_buffers: None,
            precomputed_partition_artifact_uri: None,
            shuffle_partition_batches: 1024 * 10,
            shuffle_partition_concurrency: 2,
            storage_options: None,
            merge_write_pipeline_depth: 0,
        }
    }
}

impl IvfBuildParams {
    /// The clustering IVF trains with under `metric`: [`Self::kmeans_algorithm`]
    /// when set, otherwise e-means for L2 and cosine and Lloyd for every other
    /// metric. Errors when e-means is set for a metric it does not support.
    pub fn resolve_kmeans_algorithm(&self, metric: DistanceType) -> Result<KMeansAlgorithm> {
        match &self.kmeans_algorithm {
            Some(algorithm) => {
                algorithm.validate_metric(metric, "IVF")?;
                Ok(algorithm.clone())
            }
            None if matches!(metric, DistanceType::L2 | DistanceType::Cosine) => {
                Ok(KMeansAlgorithm::EMeans(Default::default()))
            }
            None => Ok(KMeansAlgorithm::Lloyd),
        }
    }

    /// Create a new instance of `IvfBuildParams`.
    pub fn new(num_partitions: usize) -> Self {
        Self {
            num_partitions: Some(num_partitions),
            ..Default::default()
        }
    }

    pub fn with_target_partition_size(target_partition_size: usize) -> Self {
        Self {
            target_partition_size: Some(target_partition_size),
            ..Default::default()
        }
    }

    /// Create a new instance of [`IvfBuildParams`] with centroids.
    pub fn try_with_centroids(
        num_partitions: usize,
        centroids: Arc<FixedSizeListArray>,
    ) -> Result<Self> {
        if num_partitions != centroids.len() {
            return Err(Error::index(format!(
                "IvfBuildParams::try_with_centroids: num_partitions {} != centroids.len() {}",
                num_partitions,
                centroids.len()
            )));
        }
        Ok(Self {
            num_partitions: Some(num_partitions),
            centroids: Some(centroids),
            ..Default::default()
        })
    }

    /// Validate the inputs that carry partition IDs assigned against supplied centroids.
    pub fn validate(&self) -> Result<()> {
        let mut precomputed_inputs = [
            (
                self.precomputed_shuffle_buffers.is_some(),
                "precomputed_shuffle_buffers",
            ),
            (
                self.precomputed_partitions_file.is_some(),
                "precomputed_partitions_file",
            ),
            (
                self.precomputed_partition_artifact_uri.is_some(),
                "precomputed_partition_artifact_uri",
            ),
        ]
        .into_iter()
        .filter_map(|(is_set, name)| is_set.then_some(name));
        let Some(input) = precomputed_inputs.next() else {
            return Ok(());
        };
        if let Some(other) = precomputed_inputs.next() {
            return Err(Error::invalid_input(format!(
                "{input} and {other} are mutually exclusive, but both were set"
            )));
        }
        if self.retrain {
            return Err(Error::invalid_input(format!(
                "{input} cannot be used with retrain=true because retraining changes the centroids used for partition assignment"
            )));
        }
        if self.centroids.is_none() {
            return Err(Error::invalid_input(format!(
                "{input} requires centroids to be set to those used for partition assignment"
            )));
        }
        if self.precomputed_partition_artifact_uri.as_deref() == Some("") {
            return Err(Error::invalid_input(
                "precomputed_partition_artifact_uri must be nonempty",
            ));
        }
        Ok(())
    }
}

pub fn recommended_num_partitions(num_rows: usize, target_partition_size: usize) -> usize {
    // The maximum number of partitions is 4096 to avoid slow KMeans clustering,
    // bump it once we have better clustering algorithms.
    const MAX_PARTITIONS: usize = 4096;
    (num_rows / target_partition_size).clamp(1, MAX_PARTITIONS)
}

/// The error for a precomputed partitions file whose `name` column is absent or
/// has the wrong physical type, naming what the file has instead.
fn bad_column(schema: &arrow_schema::Schema, name: &str, expected: &str) -> Error {
    let found = match schema.field_with_name(name) {
        Ok(field) => format!("found {}", field.data_type()),
        Err(_) => "no such column".to_string(),
    };
    Error::invalid_input(format!(
        "malformed precomputed partitions file: expected a {expected} '{name}' column, {found}"
    ))
}

/// Load precomputed partitions from disk.
///
/// Currently, because `Dataset` is not cleanly refactored from `lance` to `lance-core`,
/// we have to use `RecordBatchStream` as parameter.
pub async fn load_precomputed_partitions(
    stream: impl RecordBatchStream + Unpin + 'static,
    size_hint: usize,
) -> Result<HashMap<u64, u32>> {
    let partition_lookup = stream
        .try_fold(
            HashMap::with_capacity(size_hint),
            |mut lookup, batch| async move {
                let row_ids: &UInt64Array = batch
                    .column_by_name("row_id")
                    .and_then(|col| col.as_primitive_opt::<UInt64Type>())
                    .ok_or_else(|| bad_column(batch.schema_ref(), "row_id", "UInt64"))?;
                let partitions: &UInt32Array = batch
                    .column_by_name("partition")
                    .and_then(|col| col.as_primitive_opt::<UInt32Type>())
                    .ok_or_else(|| bad_column(batch.schema_ref(), "partition", "UInt32"))?;
                // Both columns are read through their values buffer, which
                // ignores validity, so a null would be taken for whatever the
                // buffer happens to hold there. The writer this file comes from
                // marks the fields nullable without using nulls, so reject them
                // rather than assign a row to an arbitrary partition.
                if row_ids.null_count() > 0 || partitions.null_count() > 0 {
                    return Err(Error::invalid_input(format!(
                        "malformed precomputed partitions file: nulls are not allowed \
                         ('row_id' has {}, 'partition' has {})",
                        row_ids.null_count(),
                        partitions.null_count()
                    )));
                }
                lookup.extend(
                    row_ids
                        .values()
                        .iter()
                        .copied()
                        .zip(partitions.values().iter().copied()),
                );
                Ok(lookup)
            },
        )
        .await?;

    Ok(partition_lookup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::RecordBatch;
    use arrow_array::{Float32Array, Int64Array, UInt32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_io::stream::RecordBatchStreamAdapter;
    use rstest::rstest;

    fn centroids(num_partitions: usize) -> Arc<FixedSizeListArray> {
        let values = Float32Array::from(vec![0.0_f32; num_partitions * 2]);
        Arc::new(FixedSizeListArray::try_new_from_values(values, 2).unwrap())
    }

    #[rstest]
    #[case::l2_default(DistanceType::L2, None, Some(true))]
    #[case::cosine_default(DistanceType::Cosine, None, Some(true))]
    #[case::dot_default(DistanceType::Dot, None, Some(false))]
    #[case::hamming_default(DistanceType::Hamming, None, Some(false))]
    #[case::l2_lloyd(DistanceType::L2, Some(KMeansAlgorithm::Lloyd), Some(false))]
    #[case::dot_lloyd(DistanceType::Dot, Some(KMeansAlgorithm::Lloyd), Some(false))]
    #[case::dot_emeans(
        DistanceType::Dot,
        Some(KMeansAlgorithm::EMeans(Default::default())),
        None
    )]
    fn test_resolve_kmeans_algorithm(
        #[case] metric: DistanceType,
        #[case] kmeans_algorithm: Option<KMeansAlgorithm>,
        #[case] expect_emeans: Option<bool>,
    ) {
        let params = IvfBuildParams {
            kmeans_algorithm,
            ..IvfBuildParams::new(1024)
        };
        let resolved = params.resolve_kmeans_algorithm(metric);
        match expect_emeans {
            Some(emeans) => assert_eq!(
                matches!(resolved.unwrap(), KMeansAlgorithm::EMeans(_)),
                emeans
            ),
            None => {
                let err = resolved.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
                assert!(
                    err.to_string().contains(
                        "IVF kmeans_algorithm e-means supports only the l2 and cosine metrics, got dot"
                    ),
                    "{err}"
                );
            }
        }
    }

    fn buffers() -> (Path, Vec<String>) {
        (Path::from("buffers/data"), vec!["buffer1.lance".to_owned()])
    }

    #[rstest]
    #[case::buffers_and_partitions_file(true, true, false, true, false, "mutually exclusive")]
    #[case::artifact_and_buffers(true, false, true, true, false, "mutually exclusive")]
    #[case::artifact_and_partitions_file(false, true, true, true, false, "mutually exclusive")]
    #[case::buffers_with_retrained_centroids(
        true,
        false,
        false,
        true,
        true,
        "precomputed_shuffle_buffers cannot be used with retrain=true"
    )]
    #[case::partitions_file_with_retrained_centroids(
        false,
        true,
        false,
        true,
        true,
        "precomputed_partitions_file cannot be used with retrain=true"
    )]
    #[case::artifact_with_retrained_centroids(
        false,
        false,
        true,
        true,
        true,
        "precomputed_partition_artifact_uri cannot be used with retrain=true"
    )]
    #[case::buffers_without_centroids(
        true,
        false,
        false,
        false,
        false,
        "precomputed_shuffle_buffers requires centroids"
    )]
    #[case::partitions_file_without_centroids(
        false,
        true,
        false,
        false,
        false,
        "precomputed_partitions_file requires centroids"
    )]
    #[case::artifact_without_centroids(
        false,
        false,
        true,
        false,
        false,
        "precomputed_partition_artifact_uri requires centroids"
    )]
    fn test_validate_rejects_precomputed_inputs(
        #[case] with_buffers: bool,
        #[case] with_partitions_file: bool,
        #[case] with_artifact: bool,
        #[case] with_centroids: bool,
        #[case] with_retrain: bool,
        #[case] expected: &str,
    ) {
        let mut params = IvfBuildParams::new(2);
        if with_buffers {
            params.precomputed_shuffle_buffers = Some(buffers());
        }
        if with_partitions_file {
            params.precomputed_partitions_file = Some("partitions.lance".to_owned());
        }
        if with_artifact {
            params.precomputed_partition_artifact_uri = Some("artifact".to_owned());
        }
        if with_centroids {
            params.centroids = Some(centroids(2));
        }
        params.retrain = with_retrain;

        let err = params.validate().unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "expected InvalidInput, got: {err:?}"
        );
        assert!(
            err.to_string().contains(expected),
            "expected the message to mention {expected:?}, got: {err}"
        );
    }

    #[rstest]
    #[case::nothing_precomputed(false, false)]
    #[case::buffers_with_centroids(true, false)]
    #[case::partitions_file_with_centroids(false, true)]
    fn test_validate_accepts_supported_combinations(
        #[case] with_buffers: bool,
        #[case] with_partitions_file: bool,
    ) {
        let mut params = IvfBuildParams::try_with_centroids(2, centroids(2)).unwrap();
        if with_buffers {
            params.precomputed_shuffle_buffers = Some(buffers());
        }
        if with_partitions_file {
            params.precomputed_partitions_file = Some("partitions.lance".to_owned());
        }

        params.validate().unwrap();
    }

    fn stream_of(batches: Vec<RecordBatch>) -> impl RecordBatchStream + Unpin {
        let schema = batches[0].schema();
        RecordBatchStreamAdapter::new(schema, futures::stream::iter(batches.into_iter().map(Ok)))
    }

    /// A well-formed batch: `row_id` UInt64, `partition` UInt32, no nulls.
    fn good_batch(row_ids: Vec<u64>, partitions: Vec<u32>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("partition", DataType::UInt32, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(UInt32Array::from(partitions)),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_load_precomputed_partitions_merges_batches() {
        let lookup = load_precomputed_partitions(
            stream_of(vec![
                good_batch(vec![7, 9], vec![1, 2]),
                good_batch(vec![4], vec![3]),
            ]),
            4,
        )
        .await
        .unwrap();
        assert_eq!(lookup.len(), 3);
        assert_eq!(lookup[&7], 1);
        assert_eq!(lookup[&9], 2);
        assert_eq!(lookup[&4], 3);
    }

    #[tokio::test]
    async fn test_load_precomputed_partitions_rejects_wrong_row_id_type() {
        // A file whose row_id column is Int64 used to panic in the unchecked
        // downcast; it must surface as an input error.
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "row_id",
            DataType::Int64,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1i64]))]).unwrap();
        let err = load_precomputed_partitions(stream_of(vec![batch]), 4)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("row_id") && msg.contains("Int64"),
            "got: {msg}"
        );
    }

    #[tokio::test]
    async fn test_load_precomputed_partitions_rejects_missing_partition_column() {
        // The branch that replaced `.expect("… missing partition column")`.
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "row_id",
            DataType::UInt64,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(UInt64Array::from(vec![1u64]))]).unwrap();
        let err = load_precomputed_partitions(stream_of(vec![batch]), 4)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("partition") && msg.contains("no such column"),
            "got: {msg}"
        );
    }

    #[tokio::test]
    async fn test_load_precomputed_partitions_rejects_wrong_partition_type() {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("row_id", DataType::UInt64, false),
            Field::new("partition", DataType::Float32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(vec![1u64])),
                Arc::new(Float32Array::from(vec![0.0f32])),
            ],
        )
        .unwrap();
        let err = load_precomputed_partitions(stream_of(vec![batch]), 4)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("partition") && msg.contains("Float32"),
            "got: {msg}"
        );
    }

    /// Nulls are read through the values buffer, so a null partition would
    /// silently land the row in whatever partition the buffer holds, and a
    /// null row id would assign some other row.
    #[rstest::rstest]
    #[case::null_partition(vec![Some(1), Some(2)], vec![Some(0), None], "'partition' has 1")]
    #[case::null_row_id(vec![None, Some(2)], vec![Some(0), Some(1)], "'row_id' has 1")]
    #[tokio::test]
    async fn test_load_precomputed_partitions_rejects_nulls(
        #[case] row_ids: Vec<Option<u64>>,
        #[case] partitions: Vec<Option<u32>>,
        #[case] expected: &str,
    ) {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("row_id", DataType::UInt64, true),
            Field::new("partition", DataType::UInt32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(row_ids)),
                Arc::new(UInt32Array::from(partitions)),
            ],
        )
        .unwrap();
        let err = load_precomputed_partitions(stream_of(vec![batch]), 4)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got: {err:?}");
        assert!(err.to_string().contains(expected), "got: {err}");
    }
}
