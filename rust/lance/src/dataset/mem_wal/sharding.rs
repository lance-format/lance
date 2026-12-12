// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Arrow-native evaluation for MemWAL sharding specs.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::{AsArray, as_primitive_array};
use arrow_array::types::{
    Date32Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, GenericStringArray, Int32Array, LargeStringArray,
    OffsetSizeTrait, RecordBatch, StringArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use arrow_select::nullif::nullif;
use lance_core::{
    Error, Result,
    datatypes::{FieldId, Schema as LanceSchema},
};
use lance_index::mem_wal::{ShardingField, ShardingSpec};

const BUCKET_TRANSFORM: &str = "bucket";
const IDENTITY_TRANSFORM: &str = "identity";
const UNSHARDED_TRANSFORM: &str = "unsharded";
const NUM_BUCKETS_PARAM: &str = "num_buckets";
const COLUMN_PARAM: &str = "column";
const MURMUR3_SEED: i32 = 0;

/// Evaluate a MemWAL sharding specification against an Arrow record batch.
///
/// The returned batch has one column per [`ShardingField`] in `spec`, with the
/// column names taken from `field_id`. Bucket sharding returns `Int32` bucket
/// IDs. Identity sharding returns the source values. A null parent struct
/// makes its child null for both transforms. Unsharded sharding returns
/// `Int32` zeros.
pub fn evaluate_sharding_spec(
    batch: &RecordBatch,
    spec: &ShardingSpec,
    schema: &LanceSchema,
) -> Result<RecordBatch> {
    evaluate_with_sources(batch, spec, Sources::Schema(schema))
}

/// Evaluate a MemWAL sharding specification that embeds source column names.
///
/// Prefer [`evaluate_sharding_spec`] for table-bound evaluation. This helper is
/// for specs that carry a `column` parameter for each source-dependent field.
pub fn evaluate_sharding_spec_with_embedded_columns(
    batch: &RecordBatch,
    spec: &ShardingSpec,
) -> Result<RecordBatch> {
    evaluate_sharding_spec_with_source_columns(batch, spec, &HashMap::new())
}

/// Evaluate a MemWAL sharding specification with an explicit field-id mapping.
///
/// Prefer [`evaluate_sharding_spec`] for table-bound evaluation. This helper is
/// for literal top-level names. For nested fields use
/// [`evaluate_sharding_spec_with_source_paths`].
pub fn evaluate_sharding_spec_with_source_columns(
    batch: &RecordBatch,
    spec: &ShardingSpec,
    source_id_to_column: &HashMap<FieldId, String>,
) -> Result<RecordBatch> {
    evaluate_with_sources(batch, spec, Sources::Columns(source_id_to_column))
}

/// Evaluate a sharding spec with paths resolved by a language binding.
///
/// Each path lists the root column followed by its struct children. A dot
/// within a component is part of the name.
///
/// ```
/// # use std::collections::HashMap;
/// # use arrow_array::RecordBatch;
/// # use lance::dataset::mem_wal::evaluate_sharding_spec_with_source_paths;
/// # use lance_core::FieldId;
/// # use lance_index::mem_wal::ShardingSpec;
/// # fn example(batch: &RecordBatch, spec: &ShardingSpec) -> lance::Result<RecordBatch> {
/// let paths = HashMap::from([(FieldId::from(7), vec!["user".into(), "region".into()])]);
/// evaluate_sharding_spec_with_source_paths(batch, spec, &paths)
/// # }
/// ```
pub fn evaluate_sharding_spec_with_source_paths(
    batch: &RecordBatch,
    spec: &ShardingSpec,
    paths: &HashMap<FieldId, Vec<String>>,
) -> Result<RecordBatch> {
    evaluate_with_sources(batch, spec, Sources::Paths(paths))
}

enum Sources<'a> {
    Schema(&'a LanceSchema),
    Columns(&'a HashMap<FieldId, String>),
    Paths(&'a HashMap<FieldId, Vec<String>>),
}

fn evaluate_with_sources(
    batch: &RecordBatch,
    spec: &ShardingSpec,
    sources: Sources<'_>,
) -> Result<RecordBatch> {
    let mut fields = Vec::with_capacity(spec.fields.len());
    let mut columns = Vec::with_capacity(spec.fields.len());

    for field in &spec.fields {
        let source = || source_column(batch, field, &sources);
        let column: ArrayRef = match field.transform.as_deref() {
            Some(BUCKET_TRANSFORM) => evaluate_bucket_sharding(source()?.as_ref(), field)?,
            Some(IDENTITY_TRANSFORM) => source()?,
            Some(UNSHARDED_TRANSFORM) => Arc::new(Int32Array::from(vec![0; batch.num_rows()])),
            other => {
                return Err(Error::invalid_input(format!(
                    "Unsupported MemWAL sharding transform for field '{}': {:?}",
                    field.field_id, other
                )));
            }
        };
        fields.push(Field::new(
            field.field_id.clone(),
            column.data_type().clone(),
            column.is_nullable(),
        ));
        columns.push(column);
    }

    Ok(RecordBatch::try_new(
        Arc::new(ArrowSchema::new(fields)),
        columns,
    )?)
}

fn source_column(
    batch: &RecordBatch,
    field: &ShardingField,
    sources: &Sources<'_>,
) -> Result<ArrayRef> {
    if let Some(name) = field.parameters.get(COLUMN_PARAM)
        && !name.trim().is_empty()
    {
        return top_level_column(batch, name).cloned();
    }
    let Some(&source_id) = field.source_ids.first() else {
        return Err(Error::invalid_input(format!(
            "MemWAL sharding field '{}' has no source column",
            field.field_id
        )));
    };
    let unmapped = || {
        Error::invalid_input(format!(
            "MemWAL sharding field '{}' source id {} was not mapped to a batch column",
            field.field_id, source_id
        ))
    };

    match sources {
        Sources::Columns(columns) => {
            top_level_column(batch, columns.get(&source_id).ok_or_else(unmapped)?).cloned()
        }
        Sources::Schema(schema) => {
            let path = schema
                .field_ancestry_by_id(source_id)
                .ok_or_else(unmapped)?;
            column_by_path(
                batch,
                source_id,
                path.into_iter().map(|field| field.name.as_str()),
            )
        }
        Sources::Paths(paths) => {
            let path = paths.get(&source_id).ok_or_else(unmapped)?;
            column_by_path(batch, source_id, path.iter().map(String::as_str))
        }
    }
}

fn top_level_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch.column_by_name(name).ok_or_else(|| {
        Error::invalid_input(format!(
            "Sharding source column '{name}' not found in batch"
        ))
    })
}

fn column_by_path<'a>(
    batch: &RecordBatch,
    source_id: FieldId,
    mut path: impl Iterator<Item = &'a str>,
) -> Result<ArrayRef> {
    let root = path.next().ok_or_else(|| {
        Error::invalid_input(format!("Empty path for sharding source id {source_id}"))
    })?;
    let mut column = top_level_column(batch, root)?;
    let mut parent_nulls = None;
    for child in path {
        parent_nulls = NullBuffer::union(parent_nulls.as_ref(), column.nulls());
        column = column
            .as_struct_opt()
            .and_then(|parent| parent.column_by_name(child))
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "Sharding source id {source_id} requires struct child '{child}' in batch"
                ))
            })?;
    }
    // Arrow may store a valid child value under a null struct.
    match parent_nulls {
        Some(nulls) if nulls.null_count() > 0 => Ok(nullif(
            column.as_ref(),
            &BooleanArray::new(!nulls.inner(), None),
        )?),
        _ => Ok(column.clone()),
    }
}

fn evaluate_bucket_sharding(column: &dyn Array, field: &ShardingField) -> Result<ArrayRef> {
    let num_buckets = field
        .parameters
        .get(NUM_BUCKETS_PARAM)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Bucket sharding field '{}' missing '{}' parameter",
                field.field_id, NUM_BUCKETS_PARAM
            ))
        })?
        .parse::<i32>()
        .map_err(|e| {
            Error::invalid_input(format!(
                "Bucket sharding field '{}' has invalid num_buckets '{}': {}",
                field.field_id, field.parameters[NUM_BUCKETS_PARAM], e
            ))
        })?;
    if num_buckets <= 0 {
        return Err(Error::invalid_input(format!(
            "Bucket sharding field '{}' requires positive num_buckets, got {}",
            field.field_id, num_buckets
        )));
    }

    let bucket_ids = bucket_array_values(column, num_buckets, MURMUR3_SEED)?;
    Ok(Arc::new(Int32Array::from(bucket_ids)))
}

#[inline]
fn bucket_id(hash: i32, num_buckets: i32) -> i32 {
    (hash & i32::MAX) % num_buckets
}

fn bucket_array_values(array: &dyn Array, num_buckets: i32, seed: i32) -> Result<Vec<i32>> {
    // Check all-null (including empty) before matching DataType to preserve
    // the per-row behavior where is_null() short-circuits before type dispatch.
    if array.null_count() == array.len() {
        return Ok(vec![bucket_id(seed, num_buckets); array.len()]);
    }
    match array.data_type() {
        DataType::Boolean => {
            let array = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            Ok(bucket_booleans(array, num_buckets, seed))
        }
        DataType::Int8 => Ok(bucket_primitive::<Int8Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v as i32, seed),
        )),
        DataType::Int16 => Ok(bucket_primitive::<Int16Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v as i32, seed),
        )),
        DataType::Int32 => Ok(bucket_primitive::<Int32Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v, seed),
        )),
        DataType::Date32 => Ok(bucket_primitive::<Date32Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v, seed),
        )),
        DataType::Int64 => Ok(bucket_primitive::<Int64Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_long(v, seed),
        )),
        DataType::UInt8 => Ok(bucket_primitive::<UInt8Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v as i32, seed),
        )),
        DataType::UInt16 => Ok(bucket_primitive::<UInt16Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v as i32, seed),
        )),
        DataType::UInt32 => Ok(bucket_primitive::<UInt32Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(v as i32, seed),
        )),
        DataType::UInt64 => Ok(bucket_primitive::<UInt64Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_long(v as i64, seed),
        )),
        DataType::Float32 => Ok(bucket_primitive::<Float32Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_int(canonical_f32_bits(v) as i32, seed),
        )),
        DataType::Float64 => Ok(bucket_primitive::<Float64Type, _>(
            array,
            num_buckets,
            seed,
            |v| hash_long(canonical_f64_bits(v) as i64, seed),
        )),
        DataType::Timestamp(unit, _) => match unit {
            arrow_schema::TimeUnit::Second => Ok(bucket_primitive::<TimestampSecondType, _>(
                array,
                num_buckets,
                seed,
                |v| hash_long(v, seed),
            )),
            arrow_schema::TimeUnit::Millisecond => {
                Ok(bucket_primitive::<TimestampMillisecondType, _>(
                    array,
                    num_buckets,
                    seed,
                    |v| hash_long(v, seed),
                ))
            }
            arrow_schema::TimeUnit::Microsecond => {
                Ok(bucket_primitive::<TimestampMicrosecondType, _>(
                    array,
                    num_buckets,
                    seed,
                    |v| hash_long(v, seed),
                ))
            }
            arrow_schema::TimeUnit::Nanosecond => Ok(
                bucket_primitive::<TimestampNanosecondType, _>(array, num_buckets, seed, |v| {
                    hash_long(v, seed)
                }),
            ),
        },
        DataType::Time32(unit) => match unit {
            arrow_schema::TimeUnit::Second => Ok(bucket_primitive::<Time32SecondType, _>(
                array,
                num_buckets,
                seed,
                |v| hash_int(v, seed),
            )),
            arrow_schema::TimeUnit::Millisecond => Ok(
                bucket_primitive::<Time32MillisecondType, _>(array, num_buckets, seed, |v| {
                    hash_int(v, seed)
                }),
            ),
            _ => unreachable!(),
        },
        DataType::Time64(unit) => match unit {
            arrow_schema::TimeUnit::Microsecond => Ok(
                bucket_primitive::<Time64MicrosecondType, _>(array, num_buckets, seed, |v| {
                    hash_long(v, seed)
                }),
            ),
            arrow_schema::TimeUnit::Nanosecond => Ok(bucket_primitive::<Time64NanosecondType, _>(
                array,
                num_buckets,
                seed,
                |v| hash_long(v, seed),
            )),
            _ => unreachable!(),
        },
        DataType::Utf8 => {
            let array = array.as_any().downcast_ref::<StringArray>().unwrap();
            Ok(bucket_strings(array, num_buckets, seed))
        }
        DataType::LargeUtf8 => {
            let array = array.as_any().downcast_ref::<LargeStringArray>().unwrap();
            Ok(bucket_strings(array, num_buckets, seed))
        }
        other => Err(Error::invalid_input(format!(
            "Unsupported bucket sharding column type: {:?}",
            other
        ))),
    }
}

fn bucket_booleans(array: &BooleanArray, num_buckets: i32, seed: i32) -> Vec<i32> {
    let false_bucket = bucket_id(hash_int(0, seed), num_buckets);
    let true_bucket = bucket_id(hash_int(1, seed), num_buckets);
    if array.null_count() == 0 {
        (0..array.len())
            .map(|i| {
                if array.value(i) {
                    true_bucket
                } else {
                    false_bucket
                }
            })
            .collect()
    } else {
        let null_bucket = bucket_id(seed, num_buckets);
        let nulls = array.nulls().unwrap();
        (0..array.len())
            .map(|i| {
                if nulls.is_null(i) {
                    null_bucket
                } else if array.value(i) {
                    true_bucket
                } else {
                    false_bucket
                }
            })
            .collect()
    }
}

fn bucket_primitive<T, F>(array: &dyn Array, num_buckets: i32, seed: i32, hash_value: F) -> Vec<i32>
where
    T: arrow_array::types::ArrowPrimitiveType,
    F: Fn(T::Native) -> i32,
{
    let values = as_primitive_array::<T>(array).values();
    if array.null_count() == 0 {
        values
            .iter()
            .map(|&v| bucket_id(hash_value(v), num_buckets))
            .collect()
    } else {
        let null_bucket = bucket_id(seed, num_buckets);
        let nulls = array.nulls().unwrap();
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if nulls.is_null(i) {
                    null_bucket
                } else {
                    bucket_id(hash_value(v), num_buckets)
                }
            })
            .collect()
    }
}

fn bucket_strings<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
    num_buckets: i32,
    seed: i32,
) -> Vec<i32> {
    if array.null_count() == 0 {
        (0..array.len())
            .map(|i| bucket_id(hash_bytes(array.value(i).as_bytes(), seed), num_buckets))
            .collect()
    } else {
        let null_bucket = bucket_id(seed, num_buckets);
        let nulls = array.nulls().unwrap();
        (0..array.len())
            .map(|i| {
                if nulls.is_null(i) {
                    null_bucket
                } else {
                    bucket_id(hash_bytes(array.value(i).as_bytes(), seed), num_buckets)
                }
            })
            .collect()
    }
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0
    } else if value.is_nan() {
        0x7fc0_0000
    } else {
        value.to_bits()
    }
}

fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0
    } else if value.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        value.to_bits()
    }
}

fn hash_int(value: i32, seed: i32) -> i32 {
    fmix(mix_h1(seed, mix_k1(value)), 4)
}

fn hash_long(value: i64, seed: i32) -> i32 {
    let low = value as i32;
    let high = (value >> 32) as i32;
    let h1 = mix_h1(seed, mix_k1(low));
    let h1 = mix_h1(h1, mix_k1(high));
    fmix(h1, 8)
}

fn hash_bytes(bytes: &[u8], seed: i32) -> i32 {
    let mut h1 = seed;
    let remainder = bytes.len() % 4;
    let full_chunks_len = bytes.len() - remainder;
    for chunk in bytes[..full_chunks_len].as_chunks::<4>().0 {
        let k1 = i32::from_le_bytes(*chunk);
        h1 = mix_h1(h1, mix_k1(k1));
    }
    for byte in &bytes[full_chunks_len..] {
        h1 = mix_h1(h1, mix_k1((*byte as i8) as i32));
    }

    fmix(h1, bytes.len() as i32)
}

fn mix_k1(k1: i32) -> i32 {
    let k1 = k1.wrapping_mul(0xcc9e_2d51u32 as i32);
    k1.rotate_left(15).wrapping_mul(0x1b87_3593)
}

fn mix_h1(h1: i32, k1: i32) -> i32 {
    let h1 = h1 ^ k1;
    h1.rotate_left(13)
        .wrapping_mul(5)
        .wrapping_add(0xe654_6b64u32 as i32)
}

fn fmix(h1: i32, length: i32) -> i32 {
    let mut h1 = h1 ^ length;
    h1 ^= (h1 as u32 >> 16) as i32;
    h1 = h1.wrapping_mul(0x85eb_ca6bu32 as i32);
    h1 ^= (h1 as u32 >> 13) as i32;
    h1 = h1.wrapping_mul(0xc2b2_ae35u32 as i32);
    h1 ^ ((h1 as u32 >> 16) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{
        BooleanArray, Date32Array, Float32Array, Float64Array, Int32Array, StringArray, StructArray,
    };
    use lance_core::datatypes::Schema as LanceSchema;
    use lance_index::mem_wal::ShardingField;
    use rstest::rstest;

    fn single_field_spec(field: ShardingField) -> ShardingSpec {
        ShardingSpec {
            spec_id: 1,
            fields: vec![field],
        }
    }

    fn bucket_field(num_buckets: i32) -> ShardingField {
        ShardingField {
            field_id: "bucket".to_string(),
            source_ids: vec![FieldId::from(0)],
            transform: Some(BUCKET_TRANSFORM.to_string()),
            expression: None,
            result_type: "int32".to_string(),
            parameters: HashMap::from([(NUM_BUCKETS_PARAM.to_string(), num_buckets.to_string())]),
        }
    }

    fn lance_schema(batch: &RecordBatch) -> LanceSchema {
        LanceSchema::try_from(batch.schema().as_ref()).unwrap()
    }

    fn bucket_field_for_source(source_id: impl Into<FieldId>, num_buckets: i32) -> ShardingField {
        ShardingField {
            source_ids: vec![source_id.into()],
            ..bucket_field(num_buckets)
        }
    }

    #[test]
    fn test_evaluate_bucket_sharding_int32() {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![Some(1), Some(2), None, Some(3)])) as ArrayRef,
        )])
        .unwrap();
        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field(8)),
            &lance_schema(&batch),
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[2, 7, 0, 1]);
    }

    #[test]
    fn test_evaluate_bucket_sharding_date32() {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Date32Array::from(vec![Some(1), Some(2), None, Some(3)])) as ArrayRef,
        )])
        .unwrap();
        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field(8)),
            &lance_schema(&batch),
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[2, 7, 0, 1]);
    }

    #[test]
    fn test_evaluate_bucket_sharding_string() {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(StringArray::from(vec![Some("a"), Some("b"), None])) as ArrayRef,
        )])
        .unwrap();
        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field(8)),
            &lance_schema(&batch),
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[1, 5, 0]);
    }

    #[test]
    fn test_evaluate_bucket_sharding_scalar_types() {
        let batch = RecordBatch::try_from_iter([
            ("bool", Arc::new(BooleanArray::from(vec![true])) as ArrayRef),
            (
                "f32",
                Arc::new(Float32Array::from(vec![1.25_f32])) as ArrayRef,
            ),
            (
                "f64",
                Arc::new(Float64Array::from(vec![1.25_f64])) as ArrayRef,
            ),
        ])
        .unwrap();
        let schema = lance_schema(&batch);
        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field_for_source(0, 8)),
            &schema,
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[2]);

        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field_for_source(1, 8)),
            &schema,
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[0]);

        let result = evaluate_sharding_spec(
            &batch,
            &single_field_spec(bucket_field_for_source(2, 8)),
            &schema,
        )
        .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[0]);
    }

    #[test]
    fn test_evaluate_identity_sharding() {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])) as ArrayRef,
        )])
        .unwrap();
        let spec = single_field_spec(ShardingField {
            field_id: "identity".to_string(),
            source_ids: vec![FieldId::from(0)],
            transform: Some(IDENTITY_TRANSFORM.to_string()),
            expression: None,
            result_type: "utf8".to_string(),
            parameters: HashMap::new(),
        });
        let result = evaluate_sharding_spec(&batch, &spec, &lance_schema(&batch)).unwrap();
        assert_eq!(result.column(0).as_ref(), batch.column(0).as_ref());
    }

    #[rstest]
    #[case::nested("other")]
    #[case::same_named_top_level_column("s.key")]
    fn test_sharding_by_struct_child(#[case] other_name: &str) {
        // The second child value is hidden by its parent. The third is itself null.
        let parent = StructArray::new(
            vec![Field::new("key", DataType::Int32, true)].into(),
            vec![Arc::new(Int32Array::from(vec![Some(1), Some(2), None]))],
            Some(vec![true, false, true].into()),
        );
        let batch = RecordBatch::try_from_iter([
            ("s", Arc::new(parent) as ArrayRef),
            (
                other_name,
                Arc::new(Int32Array::from(vec![98, 99, 100])) as ArrayRef,
            ),
        ])
        .unwrap();
        // Only the struct belongs to the table. The input may have extra columns.
        let schema = lance_schema(&batch.project(&[0]).unwrap());
        let source_id = schema.field_id("s.key").unwrap();
        let spec = ShardingSpec {
            spec_id: 1,
            fields: vec![
                ShardingField {
                    field_id: "identity".into(),
                    source_ids: vec![source_id],
                    transform: Some(IDENTITY_TRANSFORM.into()),
                    expression: None,
                    result_type: "int32".into(),
                    parameters: HashMap::new(),
                },
                bucket_field_for_source(source_id, 8),
            ],
        };
        let result = evaluate_sharding_spec(&batch, &spec, &schema).unwrap();
        assert_eq!(
            as_primitive_array::<Int32Type>(result["identity"].as_ref()),
            &Int32Array::from(vec![Some(1), None, None])
        );
        assert_eq!(
            as_primitive_array::<Int32Type>(result["bucket"].as_ref()),
            &Int32Array::from(vec![2, 0, 0])
        );
    }

    #[test]
    fn test_evaluate_bucket_sharding_embedded_column() {
        let batch = RecordBatch::try_from_iter([(
            "s.key",
            Arc::new(StringArray::from(vec![Some("a"), Some("b"), None])) as ArrayRef,
        )])
        .unwrap();
        let mut field = bucket_field(8);
        field.source_ids = Vec::new();
        field
            .parameters
            .insert(COLUMN_PARAM.to_string(), "s.key".to_string());
        let result =
            evaluate_sharding_spec_with_embedded_columns(&batch, &single_field_spec(field))
                .unwrap();
        let buckets = as_primitive_array::<Int32Type>(result.column(0).as_ref());
        assert_eq!(buckets.values(), &[1, 5, 0]);
    }

    fn oracle_hash_array_value(array: &dyn Array, row_idx: usize, seed: i32) -> Result<i32> {
        if array.is_null(row_idx) {
            return Ok(seed);
        }
        match array.data_type() {
            DataType::Boolean => {
                let array = array.as_any().downcast_ref::<BooleanArray>().unwrap();
                Ok(hash_int(if array.value(row_idx) { 1 } else { 0 }, seed))
            }
            DataType::Int8 => Ok(hash_int(
                as_primitive_array::<Int8Type>(array).value(row_idx) as i32,
                seed,
            )),
            DataType::Int16 => Ok(hash_int(
                as_primitive_array::<Int16Type>(array).value(row_idx) as i32,
                seed,
            )),
            DataType::Int32 => Ok(hash_int(
                as_primitive_array::<Int32Type>(array).value(row_idx),
                seed,
            )),
            DataType::Date32 => Ok(hash_int(
                as_primitive_array::<Date32Type>(array).value(row_idx),
                seed,
            )),
            DataType::Int64 => Ok(hash_long(
                as_primitive_array::<Int64Type>(array).value(row_idx),
                seed,
            )),
            DataType::UInt8 => Ok(hash_int(
                as_primitive_array::<UInt8Type>(array).value(row_idx) as i32,
                seed,
            )),
            DataType::UInt16 => Ok(hash_int(
                as_primitive_array::<UInt16Type>(array).value(row_idx) as i32,
                seed,
            )),
            DataType::UInt32 => Ok(hash_int(
                as_primitive_array::<UInt32Type>(array).value(row_idx) as i32,
                seed,
            )),
            DataType::UInt64 => Ok(hash_long(
                as_primitive_array::<UInt64Type>(array).value(row_idx) as i64,
                seed,
            )),
            DataType::Float32 => Ok(hash_int(
                canonical_f32_bits(as_primitive_array::<Float32Type>(array).value(row_idx)) as i32,
                seed,
            )),
            DataType::Float64 => Ok(hash_long(
                canonical_f64_bits(as_primitive_array::<Float64Type>(array).value(row_idx)) as i64,
                seed,
            )),
            DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => Ok(hash_long(
                as_primitive_array::<TimestampSecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => Ok(hash_long(
                as_primitive_array::<TimestampMillisecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => Ok(hash_long(
                as_primitive_array::<TimestampMicrosecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => Ok(hash_long(
                as_primitive_array::<TimestampNanosecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Time32(arrow_schema::TimeUnit::Second) => Ok(hash_int(
                as_primitive_array::<Time32SecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Time32(arrow_schema::TimeUnit::Millisecond) => Ok(hash_int(
                as_primitive_array::<Time32MillisecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Time64(arrow_schema::TimeUnit::Microsecond) => Ok(hash_long(
                as_primitive_array::<Time64MicrosecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Time64(arrow_schema::TimeUnit::Nanosecond) => Ok(hash_long(
                as_primitive_array::<Time64NanosecondType>(array).value(row_idx),
                seed,
            )),
            DataType::Utf8 => {
                let array = array.as_any().downcast_ref::<StringArray>().unwrap();
                Ok(hash_bytes(array.value(row_idx).as_bytes(), seed))
            }
            DataType::LargeUtf8 => {
                let array = array.as_any().downcast_ref::<LargeStringArray>().unwrap();
                Ok(hash_bytes(array.value(row_idx).as_bytes(), seed))
            }
            other => Err(Error::invalid_input(format!(
                "Unsupported bucket sharding column type: {:?}",
                other
            ))),
        }
    }

    fn assert_matches_oracle(array: ArrayRef, num_buckets: i32) {
        let field = bucket_field(num_buckets);
        let actual = evaluate_bucket_sharding(array.as_ref(), &field).unwrap();
        let actual = as_primitive_array::<Int32Type>(actual.as_ref());

        let mut expected = Vec::with_capacity(array.len());
        for row_idx in 0..array.len() {
            let hash = oracle_hash_array_value(array.as_ref(), row_idx, MURMUR3_SEED).unwrap();
            expected.push((hash & i32::MAX) % num_buckets);
        }
        assert_eq!(actual, &Int32Array::from(expected));
    }

    #[test]
    fn test_evaluate_bucket_sharding_matches_oracle_all_types_and_shapes() {
        use arrow_array::{
            BinaryArray, Int8Array, Int16Array, Int64Array, Time32MillisecondArray,
            Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray,
            TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
            TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
        };

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                None,
                Some(true),
                Some(false),
            ])),
            Arc::new(BooleanArray::from(vec![true, false, true])),
            Arc::new(Int8Array::from(vec![
                Some(i8::MIN),
                Some(0),
                None,
                Some(i8::MAX),
            ])),
            Arc::new(Int16Array::from(vec![
                Some(i16::MIN),
                Some(0),
                None,
                Some(i16::MAX),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(i32::MIN),
                Some(0),
                None,
                Some(i32::MAX),
            ])),
            Arc::new(Date32Array::from(vec![
                Some(-100),
                Some(0),
                None,
                Some(20_000),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(i64::MIN),
                Some(-1),
                Some(0),
                None,
                Some(i64::MAX),
            ])),
            Arc::new(UInt8Array::from(vec![
                Some(0),
                Some(127),
                None,
                Some(u8::MAX),
            ])),
            Arc::new(UInt16Array::from(vec![
                Some(0),
                Some(32_767),
                None,
                Some(u16::MAX),
            ])),
            Arc::new(UInt32Array::from(vec![
                Some(0),
                Some(i32::MAX as u32),
                None,
                Some(u32::MAX),
            ])),
            Arc::new(UInt64Array::from(vec![
                Some(0),
                Some(i64::MAX as u64),
                None,
                Some(u64::MAX),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(0.0_f32),
                Some(-0.0_f32),
                Some(f32::NAN),
                Some(f32::from_bits(0x7fc0_0001)),
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
                Some(1.25_f32),
                None,
            ])),
            Arc::new(Float64Array::from(vec![
                Some(0.0_f64),
                Some(-0.0_f64),
                Some(f64::NAN),
                Some(f64::from_bits(0x7ff8_0000_0000_0001)),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                Some(-123.456_f64),
                None,
            ])),
            Arc::new(TimestampSecondArray::from(vec![
                Some(-10),
                Some(0),
                None,
                Some(42),
            ])),
            Arc::new(
                TimestampMillisecondArray::from(vec![Some(-10), Some(0), None, Some(42)])
                    .with_timezone("UTC"),
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(-10),
                Some(0),
                None,
                Some(42),
            ])),
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(-10),
                Some(0),
                None,
                Some(42),
            ])),
            Arc::new(Time32SecondArray::from(vec![
                Some(0),
                Some(3600),
                None,
                Some(86399),
            ])),
            Arc::new(Time32MillisecondArray::from(vec![
                Some(0),
                Some(1234),
                None,
                Some(99999),
            ])),
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(0),
                Some(123456),
                None,
                Some(999999),
            ])),
            Arc::new(Time64NanosecondArray::from(vec![
                Some(0),
                Some(123456789),
                None,
                Some(1),
            ])),
            Arc::new(StringArray::from(vec![
                Some(""),
                Some("a"),
                Some("ab"),
                Some("abc"),
                Some("abcd"),
                Some("abcde"),
                Some("🚀utf8"),
                None,
            ])),
            Arc::new(LargeStringArray::from(vec![
                Some(""),
                Some("a"),
                Some("ab"),
                Some("abc"),
                Some("abcd"),
                Some("abcde"),
                Some("🚀utf8"),
                None,
            ])),
            // Empty, single-row, all-null, and non-null slices
            Arc::new(Int64Array::from(Vec::<i64>::new())),
            Arc::new(Int64Array::from(vec![42])),
            Arc::new(Int64Array::from(vec![None])),
            Arc::new(Int64Array::new_null(5)),
            Arc::new(StringArray::from(vec!["x", "y", "z"])),
            Arc::new(StringArray::from(vec![None::<&str>, None, None])),
            // Unsupported empty and all-null arrays match original short-circuit behavior
            Arc::new(BinaryArray::from(Vec::<Option<&[u8]>>::new())),
            Arc::new(BinaryArray::from(vec![None::<&[u8]>, None])),
        ];

        for num_buckets in [1, 8, 64] {
            for arr in &arrays {
                assert_matches_oracle(arr.clone(), num_buckets);
                if arr.len() >= 3 {
                    assert_matches_oracle(arr.slice(1, arr.len() - 2), num_buckets);
                }
            }
        }

        // Unsupported non-empty, non-null array must still error.
        let unsupported = BinaryArray::from(vec![Some(b"abc".as_slice())]);
        let err = evaluate_bucket_sharding(&unsupported, &bucket_field(8)).unwrap_err();
        assert!(
            err.to_string()
                .contains("Unsupported bucket sharding column type")
        );
    }
}
