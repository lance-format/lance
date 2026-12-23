// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type, Int8Type, UInt8Type};
use arrow_array::{Array, FixedSizeListArray};
use lance_index::vector::ivf::storage::IvfModel;
use lance_linalg::distance::DistanceType;
use lance_table::format::{IndexFile, IndexMetadata};
use std::cell::RefCell;
use uuid::Uuid;

use crate::Dataset;
use lance_table::feature_flags::{IVF_FINGERPRINT_CONFIG, IVF_FINGERPRINT_KEY};
use std::collections::HashMap;

tokio::task_local! {
    // Only local builders can attest to their outputs. A serialized worker
    // result or a staged coverage receipt is not a routing attestation.
    pub(in crate::index) static LOCAL_OUTPUTS: Vec<IndexMetadata>;

    // Rewrite assigns coverage at commit, so match the physical output and
    // its inherited identity, not the final fragment bitmap.
    pub static LOCAL_REMAPS: RefCell<HashMap<Uuid, RemappedRouting>>;
}

/// Physical output of a model-preserving remap, scoped to its commit.
pub struct RemappedRouting {
    base_id: Option<u32>,
    files: Option<Vec<IndexFile>>,
    fingerprint: String,
}

impl RemappedRouting {
    pub fn record(source: &IndexMetadata, target: Uuid, files: &Option<Vec<IndexFile>>) {
        if let Some(value) = source.metadata.get(IVF_FINGERPRINT_KEY) {
            let _ = LOCAL_REMAPS.try_with(|outputs| {
                outputs.borrow_mut().insert(
                    target,
                    Self {
                        base_id: if target == source.uuid {
                            source.base_id
                        } else {
                            None
                        },
                        files: files.clone(),
                        fingerprint: value.clone(),
                    },
                );
            });
        }
    }

    pub fn matches(segment: &IndexMetadata, value: &str) -> bool {
        LOCAL_REMAPS
            .try_with(|outputs| {
                outputs.borrow().get(&segment.uuid).is_some_and(|output| {
                    output.base_id == segment.base_id
                        && output.files == segment.files
                        && output.fingerprint == value
                })
            })
            .unwrap_or(false)
    }
}

pub(in crate::index) fn is_local_build_output(segment: &IndexMetadata) -> bool {
    LOCAL_OUTPUTS
        .try_with(|outputs| outputs.contains(segment))
        .unwrap_or(false)
}

const FINGERPRINT_SIZE: usize = 32;
/// Domain separator for the v1 encoding.
const FINGERPRINT_DOMAIN: &[u8] = b"lance.coarse_quantizer.v1";

/// Content identity of the state used to route queries to IVF partitions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CoarseQuantizerFingerprint([u8; FINGERPRINT_SIZE]);

impl CoarseQuantizerFingerprint {
    /// Compute an identity from the final IVF model that will be written.
    ///
    /// Unsupported or incomplete models return `None`, which makes readers use
    /// per-segment routing.
    pub fn from_model(ivf: &IvfModel, metric: DistanceType) -> Option<Self> {
        let centroids = ivf.centroids_array()?;
        if centroids.null_count() != 0 || centroids.values().null_count() != 0 {
            return None;
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(FINGERPRINT_DOMAIN);
        hasher.update(&[metric_tag(metric)]);
        hasher.update(&(centroids.len() as u64).to_le_bytes());
        hasher.update(&(centroids.value_length() as u64).to_le_bytes());
        hash_centroids(&mut hasher, centroids)?;
        Some(Self(*hasher.finalize().as_bytes()))
    }

    pub(crate) fn enabled(dataset: &Dataset) -> bool {
        dataset
            .manifest
            .config
            .get(IVF_FINGERPRINT_CONFIG)
            .is_some_and(|v| v == "true")
    }

    pub(crate) fn from_metadata(index: &IndexMetadata) -> Option<Self> {
        let value = index.metadata.get(IVF_FINGERPRINT_KEY)?;
        if value.len() != 64 || value.bytes().any(|byte| byte.is_ascii_uppercase()) {
            return None;
        }
        blake3::Hash::from_hex(value)
            .ok()
            .map(|digest| Self(*digest.as_bytes()))
    }

    pub(crate) fn write(self, metadata: &mut HashMap<String, String>) {
        metadata.insert(
            IVF_FINGERPRINT_KEY.to_owned(),
            blake3::Hash::from(self.0).to_hex().to_string(),
        );
    }
}

#[cfg(test)]
pub fn common_fingerprint(indices: &[IndexMetadata]) -> Option<CoarseQuantizerFingerprint> {
    let mut indices = indices.iter();
    let expected = CoarseQuantizerFingerprint::from_metadata(indices.next()?)?;
    indices
        .all(|index| CoarseQuantizerFingerprint::from_metadata(index) == Some(expected))
        .then_some(expected)
}

#[cfg(test)]
pub async fn assert_stored_fingerprint(
    dataset: &Dataset,
    column: &str,
) -> CoarseQuantizerFingerprint {
    use crate::index::DatasetIndexExt;
    use crate::index::loading::DatasetIndexInternalExt;
    use lance_index::metrics::NoOpMetricsCollector;

    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let segment = &indices[0];
    let index = dataset
        .open_vector_index(column, &segment.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let expected =
        CoarseQuantizerFingerprint::from_model(index.ivf_model(), index.metric_type()).unwrap();
    assert_eq!(
        CoarseQuantizerFingerprint::from_metadata(segment),
        Some(expected)
    );
    expected
}

fn metric_tag(metric: DistanceType) -> u8 {
    match metric {
        DistanceType::L2 => 1,
        DistanceType::Cosine => 2,
        DistanceType::Dot => 3,
        DistanceType::Hamming => 4,
    }
}

fn hash_centroids(hasher: &mut blake3::Hasher, centroids: &FixedSizeListArray) -> Option<()> {
    let values = centroids.values();
    macro_rules! hash_values {
        ($tag:literal, $ty:ty) => {{
            hasher.update(&[$tag]);
            let scalars = values.as_primitive::<$ty>().values();
            #[cfg(target_endian = "little")]
            hasher.update(scalars.inner().as_slice());
            #[cfg(target_endian = "big")]
            for value in scalars {
                hasher.update(&value.to_le_bytes());
            }
        }};
    }
    match values.data_type() {
        arrow_schema::DataType::Float16 => hash_values!(1, Float16Type),
        arrow_schema::DataType::Float32 => hash_values!(2, Float32Type),
        arrow_schema::DataType::Float64 => hash_values!(3, Float64Type),
        arrow_schema::DataType::UInt8 => hash_values!(4, UInt8Type),
        arrow_schema::DataType::Int8 => hash_values!(5, Int8Type),
        _ => return None,
    }
    Some(())
}

#[cfg(test)]
mod tests {

    use arrow_array::{Float32Array, Float64Array};
    use lance_arrow::FixedSizeListArrayExt;

    use super::*;

    fn model_f32(values: Vec<f32>, dimension: i32) -> IvfModel {
        IvfModel::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), dimension).unwrap(),
            None,
        )
    }

    #[test]
    fn fingerprint_matches_v1_encoding() {
        // Expected digest from the v1 byte layout, independent of the encoder.
        let model = model_f32(vec![1.0, -2.0, -0.0, 0.5, 4.0, -8.0], 3);
        let fingerprint = CoarseQuantizerFingerprint::from_model(&model, DistanceType::L2).unwrap();
        assert_eq!(
            fingerprint.0,
            [
                0x84, 0x62, 0xf5, 0x1c, 0x6f, 0xa0, 0x65, 0x01, 0x5a, 0x58, 0x60, 0x47, 0x22, 0x93,
                0x5a, 0xb8, 0xbb, 0x70, 0x59, 0x73, 0x68, 0x58, 0x38, 0x23, 0x9f, 0xd5, 0x6c, 0x83,
                0xc5, 0x24, 0xe2, 0x14,
            ]
        );
    }

    #[test]
    fn hash_only_logical_centroid_bytes() {
        let values = [f32::from_bits(0x7fc00001), -0.0, 0.0, f32::INFINITY];
        let padded = Float32Array::from_iter_values(
            [42.0, 99.0].into_iter().chain(values).chain([3.0, 4.0]),
        );
        let centroids = FixedSizeListArray::try_new_from_values(padded, 2)
            .unwrap()
            .slice(1, 2);
        let mut actual = blake3::Hasher::new();
        hash_centroids(&mut actual, &centroids).unwrap();
        let mut expected = blake3::Hasher::new();
        expected.update(&[2]);
        for value in values {
            expected.update(&value.to_bits().to_le_bytes());
        }
        assert_eq!(actual.finalize(), expected.finalize());
    }

    #[test]
    fn fingerprint_describes_final_routing_state() {
        let first = model_f32(vec![1.0, 2.0, 3.0, 4.0], 2);
        let same = model_f32(vec![1.0, 2.0, 3.0, 4.0], 2);
        let reordered = model_f32(vec![3.0, 4.0, 1.0, 2.0], 2);
        let reshaped = model_f32(vec![1.0, 2.0, 3.0, 4.0], 1);
        let f64_model = IvfModel::new(
            FixedSizeListArray::try_new_from_values(
                Float64Array::from(vec![1.0, 2.0, 3.0, 4.0]),
                2,
            )
            .unwrap(),
            None,
        );

        let fingerprint = CoarseQuantizerFingerprint::from_model(&first, DistanceType::L2).unwrap();
        assert_eq!(
            fingerprint,
            CoarseQuantizerFingerprint::from_model(&same, DistanceType::L2).unwrap()
        );
        assert_ne!(
            fingerprint,
            CoarseQuantizerFingerprint::from_model(&reordered, DistanceType::L2).unwrap()
        );
        assert_ne!(
            fingerprint,
            CoarseQuantizerFingerprint::from_model(&reshaped, DistanceType::L2).unwrap()
        );
        assert_ne!(
            fingerprint,
            CoarseQuantizerFingerprint::from_model(&first, DistanceType::Dot).unwrap()
        );
        assert_ne!(
            fingerprint,
            CoarseQuantizerFingerprint::from_model(&f64_model, DistanceType::L2).unwrap()
        );
    }
}
