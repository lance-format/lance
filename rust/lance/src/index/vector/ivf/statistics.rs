// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Statistics serialization for IVF vector indices.

use std::sync::Once;

use arrow::datatypes::UInt8Type;
use arrow_array::{
    Array, FixedSizeListArray,
    cast::AsArray,
    types::{Float16Type, Float32Type, Float64Type},
};
use arrow_schema::DataType;
use lance_core::{Error, Result, utils::parse::parse_env_as_bool};
use lance_index::Index;
use lance_index::vector::{
    bq::builder::RabitQuantizer,
    flat::index::{FlatBinQuantizer, FlatIndex, FlatQuantizer},
    hnsw::HNSW,
    pq::ProductQuantizer,
    quantizer::QuantizationType,
    sq::ScalarQuantizer,
};
use lance_linalg::distance::DistanceType;
use log::warn;
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};

use super::v2::IVFIndex as V2IvfIndex;
use crate::index::vector::IndexFileVersion;

#[derive(Serialize)]
pub struct IvfIndexPartitionStatistics {
    pub(super) size: u32,
}

#[derive(Serialize)]
pub struct IvfIndexStatistics {
    pub(super) index_type: String,
    pub(super) uuid: String,
    pub(super) uri: String,
    pub(super) metric_type: String,
    pub(super) num_partitions: usize,
    pub(super) sub_index: serde_json::Value,
    pub(super) partitions: Vec<IvfIndexPartitionStatistics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) centroids: Option<Vec<Vec<f32>>>,
    pub(super) loss: Option<f64>,
    pub(super) index_file_version: IndexFileVersion,
}

/// Environment variable controlling whether vector index statistics include
/// the centroid vectors. When unset, centroids are still included for
/// backward compatibility, but a one-time warning is logged. Set to a truthy
/// value (e.g. `1`, `true`) to keep the current behavior without the warning,
/// or any other value (e.g. `0`, `false`) to omit centroids from stats.
pub const LANCE_INCLUDE_VECTOR_CENTROIDS_ENV: &str = "LANCE_INCLUDE_VECTOR_CENTROIDS";

/// Determine whether vector index statistics should include centroids, honoring
/// `LANCE_INCLUDE_VECTOR_CENTROIDS` and logging the one-time deprecation
/// warning when unset.
pub fn include_vector_centroids_in_stats() -> bool {
    static WARN_ONCE: Once = Once::new();

    if std::env::var(LANCE_INCLUDE_VECTOR_CENTROIDS_ENV).is_err() {
        WARN_ONCE.call_once(|| {
            warn!(
                "Vector index statistics currently include centroids, which can use \
                 significant memory for large indexes. In a future release, centroids \
                 will be excluded from statistics by default. Set {}=true to preserve \
                 the current behavior (and silence this warning), or {}=false to opt \
                 in to the new behavior now.",
                LANCE_INCLUDE_VECTOR_CENTROIDS_ENV, LANCE_INCLUDE_VECTOR_CENTROIDS_ENV
            );
        });
    }
    parse_env_as_bool(LANCE_INCLUDE_VECTOR_CENTROIDS_ENV, true)
}

/// Read the centroids for inclusion in index stats, honoring
/// `LANCE_INCLUDE_VECTOR_CENTROIDS`.
///
/// - If the env var is set to a truthy value (per `parse_env_as_bool`),
///   returns the converted centroids.
/// - If the env var is set to any other value, returns `Ok(None)` without
///   reading the centroids.
/// - If unset, returns the converted centroids and logs a one-time
///   deprecation warning that the default will change in a future release.
pub fn maybe_centroids_for_stats(centroids: &FixedSizeListArray) -> Result<Option<Vec<Vec<f32>>>> {
    if !include_vector_centroids_in_stats() {
        return Ok(None);
    }
    Ok(Some(centroids_to_vectors(centroids)?))
}

fn centroids_to_vectors(centroids: &FixedSizeListArray) -> Result<Vec<Vec<f32>>> {
    centroids
        .iter()
        .map(|v| {
            if let Some(row) = v {
                match row.data_type() {
                    DataType::Float16 => Ok(row
                        .as_primitive::<Float16Type>()
                        .values()
                        .iter()
                        .map(|v| v.to_f32())
                        .collect::<Vec<_>>()),
                    DataType::Float32 => Ok(row.as_primitive::<Float32Type>().values().to_vec()),
                    DataType::Float64 => Ok(row
                        .as_primitive::<Float64Type>()
                        .values()
                        .iter()
                        .map(|v| *v as f32)
                        .collect::<Vec<_>>()),
                    DataType::UInt8 => Ok(row
                        .as_primitive::<UInt8Type>()
                        .values()
                        .iter()
                        .map(|v| *v as f32)
                        .collect::<Vec<_>>()),
                    _ => Err(Error::index(format!(
                        "IVF centroids must be FixedSizeList of floating number, got: {}",
                        row.data_type()
                    ))),
                }
            } else {
                Err(Error::index("Invalid centroid".to_string()))
            }
        })
        .collect()
}

/// Validate centroids in exact row order, matching [`centroids_to_vectors`]
/// error semantics (including empty-array pass-through and row-order precedence
/// between null parent rows and unsupported child types) without allocating
/// `Vec<Vec<f32>>`.
pub(super) fn validate_centroids_for_stats(centroids: &FixedSizeListArray) -> Result<()> {
    let mut checked_data_type = false;
    for i in 0..centroids.len() {
        if centroids.is_null(i) {
            return Err(Error::index("Invalid centroid".to_string()));
        }
        if !checked_data_type {
            let row = centroids.value(i);
            match row.data_type() {
                DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::UInt8 => {
                    checked_data_type = true;
                }
                dt => {
                    return Err(Error::index(format!(
                        "IVF centroids must be FixedSizeList of floating number, got: {}",
                        dt
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Serializes an `f32` through `serde_json::Value::from(f32)` so byte output
/// matches `serde_json::to_value(IvfIndexStatistics)` identically under every
/// `serde_json` feature configuration (default `f64` widening, `arbitrary_precision`,
/// `-0.0`, `NaN`/`±Inf` -> `null`) without heap allocation in default builds.
struct ValueF32(f32);

impl Serialize for ValueF32 {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serde_json::Value::from(self.0).serialize(serializer)
    }
}

struct StreamingCentroidRow<'a>(&'a dyn Array);

impl Serialize for StreamingCentroidRow<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self.0.data_type() {
            DataType::Float16 => serializer.collect_seq(
                self.0
                    .as_primitive::<Float16Type>()
                    .values()
                    .iter()
                    .map(|v| ValueF32(v.to_f32())),
            ),
            DataType::Float32 => serializer.collect_seq(
                self.0
                    .as_primitive::<Float32Type>()
                    .values()
                    .iter()
                    .map(|&v| ValueF32(v)),
            ),
            DataType::Float64 => serializer.collect_seq(
                self.0
                    .as_primitive::<Float64Type>()
                    .values()
                    .iter()
                    .map(|&v| ValueF32(v as f32)),
            ),
            DataType::UInt8 => serializer.collect_seq(
                self.0
                    .as_primitive::<UInt8Type>()
                    .values()
                    .iter()
                    .map(|&v| ValueF32(v as f32)),
            ),
            dt => Err(serde::ser::Error::custom(format!(
                "IVF centroids must be FixedSizeList of floating number, got: {}",
                dt
            ))),
        }
    }
}

struct StreamingCentroids<'a>(&'a FixedSizeListArray);

impl Serialize for StreamingCentroids<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for i in 0..self.0.len() {
            // `FixedSizeListArray::value(i)` accounts for sliced arrays without
            // double-offsetting and preserves raw child buffer values regardless
            // of child validity, matching `centroids_to_vectors`.
            let row = self.0.value(i);
            seq.serialize_element(&StreamingCentroidRow(row.as_ref()))?;
        }
        seq.end()
    }
}

struct StreamingPartitions<F> {
    num_partitions: usize,
    partition_size: F,
}

impl<F: Fn(usize) -> u32> Serialize for StreamingPartitions<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.num_partitions))?;
        for part_id in 0..self.num_partitions {
            seq.serialize_element(&IvfIndexPartitionStatistics {
                size: (self.partition_size)(part_id),
            })?;
        }
        seq.end()
    }
}

struct StreamingIvfStatisticsObject<'a, F> {
    skeleton: serde_json::Map<String, serde_json::Value>,
    num_partitions: usize,
    partition_size: F,
    centroids: Option<&'a FixedSizeListArray>,
}

impl<F: Fn(usize) -> u32> Serialize for StreamingIvfStatisticsObject<'_, F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.skeleton.len()))?;
        for (key, value) in &self.skeleton {
            if key == "partitions" {
                map.serialize_entry(
                    key,
                    &StreamingPartitions {
                        num_partitions: self.num_partitions,
                        partition_size: &self.partition_size,
                    },
                )?;
            } else if key == "centroids" {
                if let Some(centroids) = self.centroids {
                    map.serialize_entry(key, &StreamingCentroids(centroids))?;
                }
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

pub(super) fn build_v2_sub_index_statistics(
    sub_index_metadata: &[String],
    mut store_stats: serde_json::Value,
    sub_index_name: &str,
    quantization_type: QuantizationType,
    distance_type: DistanceType,
) -> Result<serde_json::Value> {
    let mut sub_index_stats: serde_json::Map<String, serde_json::Value> =
        if let Some(metadata) = sub_index_metadata.iter().find(|m| !m.is_empty()) {
            serde_json::from_str(metadata)?
        } else {
            serde_json::map::Map::new()
        };
    let store_stats = store_stats.as_object_mut().ok_or(Error::internal(
        "failed to get storage metadata".to_string(),
    ))?;

    sub_index_stats.append(store_stats);
    if sub_index_name == "FLAT" {
        let qt_label = match quantization_type {
            // FlatBin is the Hamming variant of Flat; report as "FLAT".
            QuantizationType::FlatBin => "FLAT".to_string(),
            other => other.to_string(),
        };
        sub_index_stats.insert("index_type".to_string(), qt_label.into());
    } else {
        sub_index_stats.insert("index_type".to_string(), sub_index_name.into());
    }

    let sub_index_distance_type = if matches!(quantization_type, QuantizationType::Product)
        && distance_type == DistanceType::Cosine
    {
        DistanceType::L2
    } else {
        distance_type
    };
    sub_index_stats.insert(
        "metric_type".to_string(),
        sub_index_distance_type.to_string().into(),
    );

    // we need to drop some stats from the metadata
    sub_index_stats.remove("codebook_position");
    sub_index_stats.remove("codebook");
    sub_index_stats.remove("codebook_tensor");

    Ok(serde_json::Value::Object(sub_index_stats))
}

pub(super) struct V2IvfStatisticsInput<'a, M: Serialize> {
    pub(super) index_type: String,
    pub(super) uuid: String,
    pub(super) uri: String,
    pub(super) distance_type: DistanceType,
    pub(super) num_partitions: usize,
    pub(super) sub_index_metadata: &'a [String],
    pub(super) store_metadata: &'a M,
    pub(super) sub_index_name: &'a str,
    pub(super) quantization_type: QuantizationType,
    pub(super) centroids: &'a FixedSizeListArray,
    pub(super) loss: Option<f64>,
}

/// Validate centroids before parsing sub-index metadata, then stream v2 IVF
/// statistics JSON directly into `out`.
pub(super) fn write_v2_statistics_json<M, F>(
    input: V2IvfStatisticsInput<'_, M>,
    partition_size: F,
    out: &mut Vec<u8>,
) -> Result<String>
where
    M: Serialize,
    F: Fn(usize) -> u32,
{
    let include_centroids = include_vector_centroids_in_stats();
    if include_centroids {
        validate_centroids_for_stats(input.centroids)?;
    }
    let sub_index = build_v2_sub_index_statistics(
        input.sub_index_metadata,
        serde_json::to_value(input.store_metadata)?,
        input.sub_index_name,
        input.quantization_type,
        input.distance_type,
    )?;
    let index_type = input.index_type;
    write_ivf_statistics_json(
        index_type.clone(),
        input.uuid,
        input.uri,
        input.distance_type.to_string(),
        input.num_partitions,
        sub_index,
        partition_size,
        include_centroids.then_some(input.centroids),
        input.loss,
        IndexFileVersion::V3,
        out,
    )?;
    Ok(index_type)
}

/// Write an IVF index's statistics JSON directly into `out` without allocating
/// `Vec<Vec<f32>>` or a `serde_json::Value` centroid tree, preserving exact
/// byte-for-byte parity with `serde_json::to_value(IvfIndexStatistics)` under
/// both default (`BTreeMap`) and `preserve_order` (`IndexMap`) builds.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_ivf_statistics_json<F>(
    index_type: String,
    uuid: String,
    uri: String,
    metric_type: String,
    num_partitions: usize,
    sub_index: serde_json::Value,
    partition_size: F,
    centroids: Option<&FixedSizeListArray>,
    loss: Option<f64>,
    index_file_version: IndexFileVersion,
    out: &mut Vec<u8>,
) -> Result<()>
where
    F: Fn(usize) -> u32,
{
    // Insert keys in exact `IvfIndexStatistics` struct declaration order so
    // iterating `skeleton` yields alphabetical order under `BTreeMap` and
    // declaration/insertion order under `serde_json/preserve_order`.
    let mut skeleton = serde_json::Map::with_capacity(if centroids.is_some() { 10 } else { 9 });
    skeleton.insert(
        "index_type".to_string(),
        serde_json::Value::String(index_type),
    );
    skeleton.insert("uuid".to_string(), serde_json::Value::String(uuid));
    skeleton.insert("uri".to_string(), serde_json::Value::String(uri));
    skeleton.insert(
        "metric_type".to_string(),
        serde_json::Value::String(metric_type),
    );
    skeleton.insert(
        "num_partitions".to_string(),
        serde_json::to_value(num_partitions)?,
    );
    skeleton.insert("sub_index".to_string(), sub_index);
    skeleton.insert("partitions".to_string(), serde_json::Value::Null);
    if centroids.is_some() {
        skeleton.insert("centroids".to_string(), serde_json::Value::Null);
    }
    skeleton.insert("loss".to_string(), serde_json::to_value(loss)?);
    skeleton.insert(
        "index_file_version".to_string(),
        serde_json::to_value(index_file_version)?,
    );

    let obj = StreamingIvfStatisticsObject {
        skeleton,
        num_partitions,
        partition_size,
        centroids,
    };
    serde_json::to_writer(out, &obj)?;
    Ok(())
}

/// If `index` is a built-in IVF vector index (v2 or legacy), stream its
/// statistics JSON directly into `out` and return `Ok(Some(index_type))`.
/// Otherwise return `Ok(None)` without mutating `out` so the caller can fall
/// back to `index.statistics()`.
pub fn try_write_ivf_statistics_json(
    index: &dyn Index,
    out: &mut Vec<u8>,
) -> Result<Option<String>> {
    let any = index.as_any();

    macro_rules! try_v2 {
        ($sub:ty, $quant:ty) => {
            if let Some(ivf) = any.downcast_ref::<V2IvfIndex<$sub, $quant>>() {
                return ivf.write_statistics_json(out).map(Some);
            }
        };
    }

    try_v2!(FlatIndex, FlatQuantizer);
    try_v2!(FlatIndex, FlatBinQuantizer);
    try_v2!(FlatIndex, ProductQuantizer);
    try_v2!(FlatIndex, ScalarQuantizer);
    try_v2!(FlatIndex, RabitQuantizer);
    try_v2!(HNSW, FlatQuantizer);
    try_v2!(HNSW, FlatBinQuantizer);
    try_v2!(HNSW, ProductQuantizer);
    try_v2!(HNSW, ScalarQuantizer);
    try_v2!(HNSW, RabitQuantizer);

    if let Some(ivf) = any.downcast_ref::<super::IVFIndex>() {
        return ivf.write_statistics_json(out).map(Some);
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Float16Array, Float32Array, Float64Array, Int32Array, UInt8Array};
    use arrow_buffer::{NullBuffer, ScalarBuffer};
    use arrow_schema::Field;
    use half::f16;
    use serde_json::json;
    use std::sync::Arc;

    const TEST_INDEX_TYPE: &str = "IVF_PQ";
    const TEST_UUID: &str = "00000000-0000-0000-0000-000000000001";
    const TEST_URI: &str = "/tmp/index.idx";
    const TEST_METRIC_TYPE: &str = "l2";

    fn oracle_ivf_json(
        partition_sizes: &[u32],
        sub_index: serde_json::Value,
        centroids: Option<&FixedSizeListArray>,
        loss: Option<f64>,
        index_file_version: IndexFileVersion,
    ) -> Result<String> {
        let partitions = partition_sizes
            .iter()
            .map(|&size| IvfIndexPartitionStatistics { size })
            .collect();
        let centroid_vecs = match centroids {
            Some(c) => Some(centroids_to_vectors(c)?),
            None => None,
        };
        let value = serde_json::to_value(IvfIndexStatistics {
            index_type: TEST_INDEX_TYPE.to_string(),
            uuid: TEST_UUID.to_string(),
            uri: TEST_URI.to_string(),
            metric_type: TEST_METRIC_TYPE.to_string(),
            num_partitions: partition_sizes.len(),
            sub_index,
            partitions,
            centroids: centroid_vecs,
            loss,
            index_file_version,
        })?;
        Ok(serde_json::to_string(&value)?)
    }

    fn assert_streaming_matches_oracle(
        centroids: Option<&FixedSizeListArray>,
        partition_sizes: &[u32],
        loss: Option<f64>,
        version: IndexFileVersion,
    ) {
        let sub_index = json!({"index_type": "PQ", "metric_type": "l2", "num_bits": 8});
        let expected = oracle_ivf_json(
            partition_sizes,
            sub_index.clone(),
            centroids,
            loss,
            version.clone(),
        )
        .unwrap();

        if let Some(c) = centroids {
            validate_centroids_for_stats(c).unwrap();
        }
        let mut out = Vec::new();
        write_ivf_statistics_json(
            TEST_INDEX_TYPE.to_string(),
            TEST_UUID.to_string(),
            TEST_URI.to_string(),
            TEST_METRIC_TYPE.to_string(),
            partition_sizes.len(),
            sub_index,
            |part_id| partition_sizes[part_id],
            centroids,
            loss,
            version,
            &mut out,
        )
        .unwrap();
        let actual = String::from_utf8(out).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_streaming_ivf_statistics_byte_parity_sliced_and_special_floats() {
        // Float32: sliced (offset=1, len=2) with 0.1f32, -0.0f32, NaN, +/-Inf,
        // and masked child values whose raw backing buffer is nonzero.
        let f32_values = Float32Array::new(
            ScalarBuffer::from(vec![
                99.0_f32,
                88.0,
                77.0,
                0.1_f32,
                -0.0_f32,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                42.5_f32,
            ]),
            Some(NullBuffer::from(vec![
                true, true, true, false, true, true, true, true, false,
            ])),
        );
        let f32_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            3,
            Arc::new(f32_values),
            None,
        )
        .unwrap()
        .slice(1, 2);
        assert_streaming_matches_oracle(
            Some(&f32_fsl),
            &[10, 20],
            Some(0.125),
            IndexFileVersion::V3,
        );
        assert_streaming_matches_oracle(
            Some(&f32_fsl),
            &[10, 20],
            Some(f64::NAN),
            IndexFileVersion::Legacy,
        );
        assert_streaming_matches_oracle(None, &[10, 20], None, IndexFileVersion::V3);

        // Float16: sliced with masked child value
        let f16_values = Float16Array::new(
            ScalarBuffer::from(vec![
                f16::from_f32(1.0),
                f16::from_f32(2.0),
                f16::from_f32(0.1),
                f16::from_f32(-0.0),
                f16::NAN,
                f16::INFINITY,
            ]),
            Some(NullBuffer::from(vec![true, true, false, true, true, true])),
        );
        let f16_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float16, true)),
            2,
            Arc::new(f16_values),
            None,
        )
        .unwrap()
        .slice(1, 2);
        assert_streaming_matches_oracle(Some(&f16_fsl), &[3, 4], None, IndexFileVersion::V3);

        // Float64: sliced with masked child value and precision narrowing to f32
        let f64_values = Float64Array::new(
            ScalarBuffer::from(vec![
                1.0_f64,
                2.0,
                0.1_f64,
                -0.0,
                f64::NAN,
                f64::NEG_INFINITY,
            ]),
            Some(NullBuffer::from(vec![true, true, false, true, true, true])),
        );
        let f64_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float64, true)),
            2,
            Arc::new(f64_values),
            None,
        )
        .unwrap()
        .slice(1, 2);
        assert_streaming_matches_oracle(Some(&f64_fsl), &[5, 6], Some(1.5), IndexFileVersion::V3);

        // UInt8: sliced with masked child value
        let u8_values = UInt8Array::new(
            ScalarBuffer::from(vec![1_u8, 2, 127, 255, 0, 42]),
            Some(NullBuffer::from(vec![true, true, false, true, true, false])),
        );
        let u8_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            2,
            Arc::new(u8_values),
            None,
        )
        .unwrap()
        .slice(1, 2);
        assert_streaming_matches_oracle(Some(&u8_fsl), &[7, 8], None, IndexFileVersion::V3);
    }

    #[test]
    fn test_streaming_centroids_empty_array_and_error_precedence() {
        // Empty FixedSizeListArray with unsupported child type must succeed as []
        let empty_int = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            2,
            Arc::new(Int32Array::from(Vec::<i32>::new())),
            None,
        )
        .unwrap();
        assert_streaming_matches_oracle(Some(&empty_int), &[], None, IndexFileVersion::V3);

        // Row 0 null with unsupported child type: row 0 null error wins over DataType error
        let null_first_bad_type = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            2,
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Some(NullBuffer::from(vec![false, true])),
        )
        .unwrap();
        let expected_err = centroids_to_vectors(&null_first_bad_type).unwrap_err();
        let actual_err = validate_centroids_for_stats(&null_first_bad_type).unwrap_err();
        match (&actual_err, &expected_err) {
            (Error::Index { message: a, .. }, Error::Index { message: e, .. }) => {
                assert_eq!(a, e);
                assert_eq!(a, "Invalid centroid");
            }
            other => panic!("expected matching Error::Index variants, got {other:?}"),
        }

        // Row 0 valid unsupported type, row 1 null: row 0 DataType error wins over row 1 null
        let bad_type_first_null_second = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            2,
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Some(NullBuffer::from(vec![true, false])),
        )
        .unwrap();
        let expected_err = centroids_to_vectors(&bad_type_first_null_second).unwrap_err();
        let actual_err = validate_centroids_for_stats(&bad_type_first_null_second).unwrap_err();
        match (&actual_err, &expected_err) {
            (Error::Index { message: a, .. }, Error::Index { message: e, .. }) => {
                assert_eq!(a, e);
                assert!(a.contains("got: Int32"));
            }
            other => panic!("expected matching Error::Index variants, got {other:?}"),
        }

        // Competing error precedence exercised through the actual v2 writer:
        // centroid validation runs BEFORE sub-index metadata JSON parsing, and
        // leaves `out` empty on failure.
        let bad_sub_meta = vec!["{not-valid-json".to_string()];
        let mut out = Vec::new();
        let err = write_v2_statistics_json(
            V2IvfStatisticsInput {
                index_type: TEST_INDEX_TYPE.to_string(),
                uuid: TEST_UUID.to_string(),
                uri: TEST_URI.to_string(),
                distance_type: DistanceType::L2,
                num_partitions: 2,
                sub_index_metadata: &bad_sub_meta,
                store_metadata: &json!({}),
                sub_index_name: "FLAT",
                quantization_type: QuantizationType::Product,
                centroids: &null_first_bad_type,
                loss: None,
            },
            |_| 0,
            &mut out,
        )
        .unwrap_err();
        assert!(
            out.is_empty(),
            "writer must not mutate output buffer on error"
        );
        match err {
            Error::Index { message, .. } => assert_eq!(message, "Invalid centroid"),
            other => {
                panic!("expected centroid Error::Index before metadata parse error, got {other:?}")
            }
        }
    }
}
