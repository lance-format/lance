// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type, Int8Type, UInt8Type};
use arrow_array::{Array, FixedSizeListArray};
use lance_index::vector::ivf::storage::IvfModel;
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;

use crate::Dataset;
use lance_table::feature_flags::{IVF_FINGERPRINT_CONFIG, IVF_FINGERPRINT_KEY};
use std::collections::HashMap;

tokio::task_local! {
    // Only the one-process optimizer can attest to its own outputs. A serialized
    // worker result or a staged coverage receipt is not a routing attestation.
    pub(in crate::index) static LOCAL_OUTPUTS: Vec<IndexMetadata>;
}

pub(in crate::index) fn is_local_optimize_output(segment: &IndexMetadata) -> bool {
    LOCAL_OUTPUTS
        .try_with(|outputs| outputs.contains(segment))
        .unwrap_or(false)
}

const FINGERPRINT_SIZE: usize = 32;
/// Domain separator for the v1 encoding.
const FINGERPRINT_DOMAIN: &[u8] = b"lance.coarse_quantizer.v1";

/// Content identity of the state used to route queries to IVF partitions.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CoarseQuantizerFingerprint([u8; FINGERPRINT_SIZE]);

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
pub(crate) fn common_fingerprint(indices: &[IndexMetadata]) -> Option<CoarseQuantizerFingerprint> {
    let mut indices = indices.iter();
    let expected = CoarseQuantizerFingerprint::from_metadata(indices.next()?)?;
    indices
        .all(|index| CoarseQuantizerFingerprint::from_metadata(index) == Some(expected))
        .then_some(expected)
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
    match values.data_type() {
        arrow_schema::DataType::Float16 => {
            hasher.update(&[1]);
            for value in values.as_primitive::<Float16Type>().values() {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        }
        arrow_schema::DataType::Float32 => {
            hasher.update(&[2]);
            for value in values.as_primitive::<Float32Type>().values() {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        }
        arrow_schema::DataType::Float64 => {
            hasher.update(&[3]);
            for value in values.as_primitive::<Float64Type>().values() {
                hasher.update(&value.to_bits().to_le_bytes());
            }
        }
        arrow_schema::DataType::UInt8 => {
            hasher.update(&[4]);
            hasher.update(values.as_primitive::<UInt8Type>().values().as_ref());
        }
        arrow_schema::DataType::Int8 => {
            hasher.update(&[5]);
            for value in values.as_primitive::<Int8Type>().values() {
                hasher.update(&value.to_le_bytes());
            }
        }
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
