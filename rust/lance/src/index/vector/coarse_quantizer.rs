// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{Array, FixedSizeListArray};
use arrow_schema::DataType;
use lance_index::pb::{CoarseRoutingIdentity, VectorIndexDetails};
use lance_index::vector::ivf::storage::IvfModel;
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use super::details::{decode_vector_details, vector_index_details_default};
use crate::{Error, Result};

const FINGERPRINT_SIZE: usize = 32;
/// Domain separator fixed by the field-10 v1 encoding.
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

    /// Decode a validated identity from persisted index metadata.
    pub fn from_metadata(index: &IndexMetadata) -> Option<Self> {
        let details = index
            .index_details
            .as_ref()?
            .to_msg::<VectorIndexDetails>()
            .ok()?;

        let identity = details.coarse_routing_identity?;
        // Older writers may copy opaque details when replacing a segment.
        if identity.segment_uuid.as_slice() != index.uuid.as_bytes() {
            return None;
        }
        Some(Self(identity.fingerprint.try_into().ok()?))
    }

    /// Bind the final model to its physical segment without changing the grouping key.
    pub fn bind(self, segment_uuid: Uuid) -> CoarseRoutingIdentity {
        CoarseRoutingIdentity {
            segment_uuid: segment_uuid.as_bytes().to_vec(),
            fingerprint: self.0.to_vec(),
        }
    }
}

/// Update the routing identity only when the source has a recorded configuration.
pub fn with_fingerprint(
    details: Option<&prost_types::Any>,
    segment_uuid: Uuid,
    fingerprint: Option<CoarseQuantizerFingerprint>,
) -> Result<prost_types::Any> {
    // Empty details trigger inference from disk. Adding only an identity would
    // turn the protobuf default metric (L2) into a recorded metric.
    let Some(source) = details else {
        return Ok(vector_index_details_default());
    };
    let Some(mut details) = decode_vector_details(source)? else {
        return Ok(source.clone());
    };
    details.coarse_routing_identity = fingerprint.map(|fp| fp.bind(segment_uuid));
    prost_types::Any::from_msg(&details).map_err(|error| {
        Error::index(format!(
            "Failed to encode VectorIndexDetails with coarse quantizer fingerprint: {error}"
        ))
    })
}

/// Return the common identity only when every segment has the same valid value.
pub fn common_fingerprint(indices: &[IndexMetadata]) -> Option<CoarseQuantizerFingerprint> {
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
    let values = centroids.values().to_data();
    let tag = match values.data_type() {
        DataType::Float16 => 1,
        DataType::Float32 => 2,
        DataType::Float64 => 3,
        DataType::UInt8 => 4,
        DataType::Int8 => 5,
        _ => return None,
    };
    hasher.update(&[tag]);
    // Hash only the logical slice. On little-endian hosts the primitive
    // values are already in canonical byte order.
    let width = values.data_type().primitive_width()?;
    let start = values.offset() * width;
    let bytes = &values.buffers()[0].as_slice()[start..start + values.len() * width];
    if cfg!(target_endian = "little") || width == 1 {
        hasher.update(bytes);
    } else {
        for scalar in bytes.chunks_exact(width) {
            for byte in scalar.iter().rev() {
                hasher.update(&[*byte]);
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Float32Array, Float64Array, UInt16Array};
    use arrow_buffer::NullBuffer;
    use arrow_schema::Field;
    use lance_arrow::FixedSizeListArrayExt;
    use prost::Message;
    use rstest::rstest;

    use super::*;

    fn model_f32(values: Vec<f32>, dimension: i32) -> IvfModel {
        IvfModel::new(
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), dimension).unwrap(),
            None,
        )
    }

    #[test]
    fn fingerprint_matches_v1_encoding() {
        // Expected digest from the field-10 byte layout, independent of the encoder.
        // Exclude both the prefix and the suffix of a sliced Arrow buffer.
        let values = Float32Array::from(vec![9.0, 1.0, -2.0, -0.0, 0.5, 4.0, -8.0, 9.0]);
        let model = IvfModel::new(
            FixedSizeListArray::try_new_from_values(values.slice(1, 6), 3).unwrap(),
            None,
        );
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

    #[rstest]
    #[case::missing(None)]
    #[case::null_centroid(Some(FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        2,
        Arc::new(Float32Array::from(vec![1.0, 2.0])),
        Some(NullBuffer::new_null(1)),
    )))]
    #[case::null_coordinate(Some(FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![Some(1.0), None]), 2,
    ).unwrap()))]
    #[case::unsupported_scalar(Some(FixedSizeListArray::try_new_from_values(
        UInt16Array::from(vec![1, 2]), 2,
    ).unwrap()))]
    fn unsupported_models_omit_fingerprint(#[case] centroids: Option<FixedSizeListArray>) {
        let model = IvfModel {
            centroids,
            ..IvfModel::empty()
        };
        assert_eq!(
            CoarseQuantizerFingerprint::from_model(&model, DistanceType::L2),
            None
        );
    }

    #[test]
    fn fingerprint_update_preserves_details() {
        let fp = CoarseQuantizerFingerprint([1; FINGERPRINT_SIZE]);
        let uuid = Uuid::new_v4();
        let empty = vector_index_details_default();
        for source in [None, Some(&empty)] {
            let output = with_fingerprint(source, uuid, Some(fp)).unwrap();
            assert_eq!(decode_vector_details(&output).unwrap(), None);
        }

        let original = VectorIndexDetails {
            target_partition_size: 4096,
            ..Default::default()
        };
        let source = prost_types::Any::from_msg(&original).unwrap();
        let details = with_fingerprint(Some(&source), uuid, Some(fp))
            .unwrap()
            .to_msg::<VectorIndexDetails>()
            .unwrap();
        assert_eq!(details.coarse_routing_identity, Some(fp.bind(uuid)));
        assert_eq!(details.encoded_len() - original.encoded_len(), 54);
        let encoded = prost_types::Any::from_msg(&details).unwrap();
        assert_eq!(
            with_fingerprint(Some(&encoded), uuid, None)
                .unwrap()
                .to_msg::<VectorIndexDetails>()
                .unwrap(),
            original
        );
    }

    #[test]
    fn metadata_decoder_fails_closed() {
        let uuid = Uuid::new_v4();
        let metadata = |coarse_routing_identity| {
            let details = VectorIndexDetails {
                coarse_routing_identity,
                ..Default::default()
            };
            IndexMetadata {
                uuid,
                name: "vector_idx".to_string(),
                fields: vec![0],
                covering_fields: vec![],
                dataset_version: 1,
                fragment_bitmap: None,
                index_details: Some(Arc::new(prost_types::Any::from_msg(&details).unwrap())),
                index_version: 1,
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            }
        };

        let fp = CoarseQuantizerFingerprint([1; FINGERPRINT_SIZE]);
        let valid = fp.bind(uuid);
        let mut short_uuid = valid.clone();
        short_uuid.segment_uuid.pop();
        let mut short_digest = valid.clone();
        short_digest.fingerprint.pop();
        for identity in [
            None,
            Some(short_uuid),
            Some(short_digest),
            Some(fp.bind(Uuid::new_v4())),
        ] {
            assert!(CoarseQuantizerFingerprint::from_metadata(&metadata(identity)).is_none());
        }
        assert_eq!(
            CoarseQuantizerFingerprint::from_metadata(&metadata(Some(valid))),
            Some(fp)
        );

        let mut malformed = metadata(None);
        malformed.index_details = Some(Arc::new(prost_types::Any {
            type_url: "type.googleapis.com/lance.index.pb.VectorIndexDetails".to_string(),
            value: vec![0xff],
        }));
        assert!(CoarseQuantizerFingerprint::from_metadata(&malformed).is_none());
    }
}
