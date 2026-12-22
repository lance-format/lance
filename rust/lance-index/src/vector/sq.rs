// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use arrow::array::AsArray;
use arrow::datatypes::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef, FixedSizeListArray, UInt8Array};

use arrow_schema::{DataType, Field};
use builder::SQBuildParams;
use lance_arrow::*;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use num_traits::*;
use storage::{SQ_METADATA_KEY, ScalarQuantizationMetadata, ScalarQuantizationStorage};

use super::SQ_CODE_COLUMN;
use super::quantizer::{Quantization, QuantizationMetadata, QuantizationType, Quantizer};

pub mod builder;
pub(crate) mod pairwise;
pub mod storage;
pub mod transform;

/// Scalar Quantization, optimized for [Apache Arrow] buffer memory layout.
///
//
// TODO: move this to be pub(crate) once we have a better way to test it.
#[derive(Debug, Clone)]
pub struct ScalarQuantizer {
    metadata: ScalarQuantizationMetadata,
}

impl DeepSizeOf for ScalarQuantizer {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        0
    }
}

impl ScalarQuantizer {
    pub fn new(num_bits: u16, dim: usize) -> Self {
        Self {
            metadata: ScalarQuantizationMetadata {
                num_bits,
                dim,
                bounds: Range::<f64> {
                    start: f64::MAX,
                    end: f64::MIN,
                },
            },
        }
    }

    pub fn with_bounds(num_bits: u16, dim: usize, bounds: Range<f64>) -> Self {
        let mut sq = Self::new(num_bits, dim);
        sq.metadata.bounds = bounds;
        sq
    }

    pub fn num_bits(&self) -> u16 {
        self.metadata.num_bits
    }

    pub fn update_bounds<T: ArrowFloatType>(
        &mut self,
        vectors: &FixedSizeListArray,
    ) -> Result<Range<f64>> {
        let data = vectors
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .ok_or(Error::index(format!(
                "Expect to be a float vector array, got: {:?}",
                vectors.value_type()
            )))?
            .as_slice();

        self.metadata.bounds = data.iter().fold(self.metadata.bounds.clone(), |f, v| {
            f.start.min(v.as_())..f.end.max(v.as_())
        });

        Ok(self.metadata.bounds.clone())
    }

    pub fn transform<T: ArrowFloatType>(&self, data: &dyn Array) -> Result<ArrayRef> {
        let fsl = data
            .as_fixed_size_list_opt()
            .ok_or(Error::index(format!(
                "Expect to be a FixedSizeList<float> vector array, got: {:?} array",
                data.data_type()
            )))?
            .clone();
        let data = fsl
            .values()
            .as_any()
            .downcast_ref::<T::ArrayType>()
            .ok_or(Error::index(format!(
                "Expect to be a float vector array, got: {:?}",
                fsl.value_type()
            )))?
            .as_slice();

        // TODO: support SQ4
        let builder: Vec<u8> = scale_to_u8::<T>(data, &self.metadata.bounds);

        Ok(Arc::new(FixedSizeListArray::try_new_from_values(
            UInt8Array::from(builder),
            fsl.value_length(),
        )?))
    }

    pub fn bounds(&self) -> Range<f64> {
        self.metadata.bounds.clone()
    }

    /// Whether to use residual as input or not.
    pub fn use_residual(&self) -> bool {
        false
    }
}

impl TryFrom<Quantizer> for ScalarQuantizer {
    type Error = Error;
    fn try_from(value: Quantizer) -> Result<Self> {
        match value {
            Quantizer::Scalar(sq) => Ok(sq),
            _ => Err(Error::index("Expect to be a ScalarQuantizer".to_string())),
        }
    }
}

impl Quantization for ScalarQuantizer {
    type BuildParams = SQBuildParams;
    type Metadata = ScalarQuantizationMetadata;
    type Storage = ScalarQuantizationStorage;

    fn build(
        data: &dyn Array,
        distance_type: DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self> {
        let fsl = data.as_fixed_size_list_opt().ok_or(Error::index(format!(
            "SQ builder: input is not a FixedSizeList: {}",
            data.data_type()
        )))?;

        let dimension = fsl.value_length() as usize;
        if let Some(model) = &params.model {
            model.validate_for_build(
                dimension,
                &fsl.value_type(),
                distance_type,
                params.num_bits,
            )?;
            return Ok(model.quantizer());
        }

        let mut quantizer = Self::new(params.num_bits, dimension);

        match fsl.value_type() {
            DataType::Float16 => {
                quantizer.update_bounds::<Float16Type>(fsl)?;
            }
            DataType::Float32 => {
                quantizer.update_bounds::<Float32Type>(fsl)?;
            }
            DataType::Float64 => {
                quantizer.update_bounds::<Float64Type>(fsl)?;
            }
            _ => {
                return Err(Error::index(format!(
                    "SQ builder: unsupported data type: {}",
                    fsl.value_type()
                )));
            }
        }

        Ok(quantizer)
    }

    fn build_precomputed(
        data: &dyn Array,
        input_distance_type: DistanceType,
        params: &Self::BuildParams,
    ) -> Result<Self> {
        Self::build(data, input_distance_type, params)
    }

    fn retrain(&mut self, data: &dyn Array) -> Result<()> {
        let fsl = data.as_fixed_size_list_opt().ok_or(Error::index(format!(
            "SQ retrain: input is not a FixedSizeList: {}",
            data.data_type()
        )))?;

        match fsl.value_type() {
            DataType::Float16 => {
                self.update_bounds::<Float16Type>(fsl)?;
            }
            DataType::Float32 => {
                self.update_bounds::<Float32Type>(fsl)?;
            }
            DataType::Float64 => {
                self.update_bounds::<Float64Type>(fsl)?;
            }
            value_type => {
                return Err(Error::invalid_input(format!(
                    "unsupported data type {} for scalar quantizer",
                    value_type
                )));
            }
        }
        Ok(())
    }

    fn code_dim(&self) -> usize {
        self.metadata.dim
    }

    fn column(&self) -> &'static str {
        SQ_CODE_COLUMN
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef> {
        match vectors.as_fixed_size_list().value_type() {
            DataType::Float16 => self.transform::<Float16Type>(vectors),
            DataType::Float32 => self.transform::<Float32Type>(vectors),
            DataType::Float64 => self.transform::<Float64Type>(vectors),
            value_type => Err(Error::invalid_input(format!(
                "unsupported data type {} for scalar quantizer",
                value_type
            ))),
        }
    }

    fn metadata_key() -> &'static str {
        SQ_METADATA_KEY
    }

    fn quantization_type() -> QuantizationType {
        QuantizationType::Scalar
    }

    fn metadata(&self, _: Option<QuantizationMetadata>) -> Self::Metadata {
        self.metadata.clone()
    }

    fn from_metadata(metadata: &Self::Metadata, _: DistanceType) -> Result<Quantizer> {
        Ok(Quantizer::Scalar(Self {
            metadata: metadata.clone(),
        }))
    }

    fn field(&self) -> Field {
        Field::new(
            SQ_CODE_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                self.code_dim() as i32,
            ),
            true,
        )
    }
}

pub(crate) fn scale_to_u8<T: ArrowFloatType>(values: &[T::Native], bounds: &Range<f64>) -> Vec<u8> {
    if bounds.start == bounds.end {
        return vec![0; values.len()];
    }

    let type_id = std::any::TypeId::of::<T::Native>();
    if type_id == std::any::TypeId::of::<f64>() {
        // SAFETY: `TypeId` equality proves `T::Native` is literally `f64`.
        let values =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len()) };
        return scale_to_u8_f64(values, bounds);
    }
    if type_id == std::any::TypeId::of::<f32>() {
        // SAFETY: `TypeId` equality proves `T::Native` is literally `f32`.
        let values =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<f32>(), values.len()) };
        return scale_to_u8_f32(values, bounds);
    }

    let start = bounds.start;
    let range = bounds.end - start;
    values
        .iter()
        .map(|&v| {
            let v = v.to_f64().unwrap();
            let v = (v - start) * 255.0 / range;
            v as u8 // rust `as` performs saturating cast when casting float to int, so it's safe and expected here
        })
        .collect()
}

fn scale_to_u8_f64(values: &[f64], bounds: &Range<f64>) -> Vec<u8> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { scale_to_u8_f64_neon(values, bounds) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let start = bounds.start;
        let range = bounds.end - start;
        values
            .iter()
            .map(|&v| ((v - start) * 255.0 / range) as u8)
            .collect()
    }
}

fn scale_to_u8_f32(values: &[f32], bounds: &Range<f64>) -> Vec<u8> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { scale_to_u8_f32_neon(values, bounds) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let start = bounds.start;
        let range = bounds.end - start;
        values
            .iter()
            .map(|&v| ((v as f64 - start) * 255.0 / range) as u8)
            .collect()
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn scale_to_u8_f64_neon(values: &[f64], bounds: &Range<f64>) -> Vec<u8> {
    use std::arch::aarch64::*;

    let start = bounds.start;
    let range = bounds.end - start;
    let n = values.len();
    let mut out = Vec::<u8>::with_capacity(n);

    // Strictly non-FMA IEEE-754 arithmetic: (v - start) * 255.0 / range.
    // `fcvtzu` (vcvtq_u64_f64) statically truncates toward zero independent of FPCR.RMode,
    // mapping NaN and negative values to 0 and saturating values >= 2^64 to u64::MAX.
    // Unsigned saturating narrows then clamp anything >= 255 to 255, matching `f64 as u8`.
    let vstart = vdupq_n_f64(start);
    let v255 = vdupq_n_f64(255.0);
    let vrange = vdupq_n_f64(range);
    let dst = out.as_mut_ptr();
    let src = values.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees `src[i..i + 8]` and `dst[i..i + 8]` are in bounds
        // of the input slice and the allocated output vector, respectively.
        let (a0, a1, a2, a3) = unsafe {
            let p = src.add(i);
            (
                vdivq_f64(vmulq_f64(vsubq_f64(vld1q_f64(p), vstart), v255), vrange),
                vdivq_f64(
                    vmulq_f64(vsubq_f64(vld1q_f64(p.add(2)), vstart), v255),
                    vrange,
                ),
                vdivq_f64(
                    vmulq_f64(vsubq_f64(vld1q_f64(p.add(4)), vstart), v255),
                    vrange,
                ),
                vdivq_f64(
                    vmulq_f64(vsubq_f64(vld1q_f64(p.add(6)), vstart), v255),
                    vrange,
                ),
            )
        };
        let q0 = vqmovn_u32(vcombine_u32(
            vqmovn_u64(vcvtq_u64_f64(a0)),
            vqmovn_u64(vcvtq_u64_f64(a1)),
        ));
        let q1 = vqmovn_u32(vcombine_u32(
            vqmovn_u64(vcvtq_u64_f64(a2)),
            vqmovn_u64(vcvtq_u64_f64(a3)),
        ));
        // SAFETY: `i + 8 <= n` guarantees `dst[i..i + 8]` is in bounds and non-overlapping.
        unsafe { vst1_u8(dst.add(i), vqmovn_u16(vcombine_u16(q0, q1))) };
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n` guarantees both `src.add(i)` and `dst.add(i)` are in bounds.
        unsafe {
            let v = *src.add(i);
            dst.add(i).write(((v - start) * 255.0 / range) as u8);
        }
        i += 1;
    }
    // SAFETY: Every element in `0..n` has been initialized above, and `out` has capacity `>= n`.
    unsafe { out.set_len(n) };
    out
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn scale_to_u8_f32_neon(values: &[f32], bounds: &Range<f64>) -> Vec<u8> {
    use std::arch::aarch64::*;

    let start = bounds.start;
    let range = bounds.end - start;
    let n = values.len();
    let mut out = Vec::<u8>::with_capacity(n);

    // Widen f32 -> f64 and execute strictly non-FMA `(v - start) * 255.0 / range`
    // so output is bit-exact with the scalar `f64` reference path.
    let vstart = vdupq_n_f64(start);
    let v255 = vdupq_n_f64(255.0);
    let vrange = vdupq_n_f64(range);
    let dst = out.as_mut_ptr();
    let src = values.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees `src[i..i + 8]` is in bounds of the input slice.
        let (f0, f1) = unsafe {
            let p = src.add(i);
            (vld1q_f32(p), vld1q_f32(p.add(4)))
        };
        let a0 = vdivq_f64(
            vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(f0)), vstart), v255),
            vrange,
        );
        let a1 = vdivq_f64(
            vmulq_f64(vsubq_f64(vcvt_high_f64_f32(f0), vstart), v255),
            vrange,
        );
        let a2 = vdivq_f64(
            vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(f1)), vstart), v255),
            vrange,
        );
        let a3 = vdivq_f64(
            vmulq_f64(vsubq_f64(vcvt_high_f64_f32(f1), vstart), v255),
            vrange,
        );
        let q0 = vqmovn_u32(vcombine_u32(
            vqmovn_u64(vcvtq_u64_f64(a0)),
            vqmovn_u64(vcvtq_u64_f64(a1)),
        ));
        let q1 = vqmovn_u32(vcombine_u32(
            vqmovn_u64(vcvtq_u64_f64(a2)),
            vqmovn_u64(vcvtq_u64_f64(a3)),
        ));
        // SAFETY: `i + 8 <= n` guarantees `dst[i..i + 8]` is in bounds and non-overlapping.
        unsafe { vst1_u8(dst.add(i), vqmovn_u16(vcombine_u16(q0, q1))) };
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n` guarantees both `src.add(i)` and `dst.add(i)` are in bounds.
        unsafe {
            let v = *src.add(i) as f64;
            dst.add(i).write(((v - start) * 255.0 / range) as u8);
        }
        i += 1;
    }
    // SAFETY: Every element in `0..n` has been initialized above, and `out` has capacity `>= n`.
    unsafe { out.set_len(n) };
    out
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{Float16Type, Float32Type, Float64Type};
    use arrow_array::{Float16Array, Float32Array, Float64Array};
    use half::f16;

    use super::*;

    #[tokio::test]
    async fn test_f16_sq8() {
        let float_values = Vec::from_iter((0..16).map(|v| f16::from_usize(v).unwrap()));
        let float_array = Float16Array::from_iter_values(float_values.clone());
        let vectors =
            FixedSizeListArray::try_new_from_values(float_array, float_values.len() as i32)
                .unwrap();
        let mut sq = ScalarQuantizer::new(8, float_values.len());

        sq.update_bounds::<Float16Type>(&vectors).unwrap();
        assert_eq!(sq.bounds().start, float_values[0].to_f64());
        assert_eq!(
            sq.bounds().end,
            float_values.last().copied().unwrap().to_f64()
        );

        let sq_code = sq.transform::<Float16Type>(&vectors).unwrap();
        let sq_values = sq_code
            .as_fixed_size_list()
            .values()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();

        sq_values.values().iter().enumerate().for_each(|(i, v)| {
            assert_eq!(*v, (i * 17) as u8);
        });
    }

    #[tokio::test]
    async fn test_f32_sq8() {
        let float_values = Vec::from_iter((0..16).map(|v| v as f32));
        let float_array = Float32Array::from_iter_values(float_values.clone());
        let vectors =
            FixedSizeListArray::try_new_from_values(float_array, float_values.len() as i32)
                .unwrap();
        let mut sq = ScalarQuantizer::new(8, float_values.len());

        sq.update_bounds::<Float32Type>(&vectors).unwrap();
        assert_eq!(sq.bounds().start, float_values[0].to_f64().unwrap());
        assert_eq!(
            sq.bounds().end,
            float_values.last().copied().unwrap().to_f64().unwrap()
        );

        let sq_code = sq.transform::<Float32Type>(&vectors).unwrap();
        let sq_values = sq_code
            .as_fixed_size_list()
            .values()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();

        sq_values.values().iter().enumerate().for_each(|(i, v)| {
            assert_eq!(*v, (i * 17) as u8,);
        });
    }

    #[tokio::test]
    async fn test_f64_sq8() {
        let float_values = Vec::from_iter((0..16).map(|v| v as f64));
        let float_array = Float64Array::from_iter_values(float_values.clone());
        let vectors =
            FixedSizeListArray::try_new_from_values(float_array, float_values.len() as i32)
                .unwrap();
        let mut sq = ScalarQuantizer::new(8, float_values.len());

        sq.update_bounds::<Float64Type>(&vectors).unwrap();
        assert_eq!(sq.bounds().start, float_values[0]);
        assert_eq!(sq.bounds().end, float_values.last().copied().unwrap());

        let sq_code = sq.transform::<Float64Type>(&vectors).unwrap();
        let sq_values = sq_code
            .as_fixed_size_list()
            .values()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();

        sq_values.values().iter().enumerate().for_each(|(i, v)| {
            assert_eq!(*v, (i * 17) as u8,);
        });
    }

    #[tokio::test]
    async fn test_scale_to_u8_with_nan() {
        let values = vec![0.0, 1.0, 2.0, 3.0, f64::NAN];
        let bounds = Range::<f64> {
            start: 0.0,
            end: 3.0,
        };
        let u8_values = scale_to_u8::<Float64Type>(&values, &bounds);
        assert_eq!(u8_values, vec![0, 85, 170, 255, 0]);
    }

    fn scale_to_u8_oracle<T: ArrowFloatType>(values: &[T::Native], bounds: &Range<f64>) -> Vec<u8> {
        if bounds.start == bounds.end {
            return vec![0; values.len()];
        }
        let range = bounds.end - bounds.start;
        values
            .iter()
            .map(|&v| {
                let v = v.to_f64().unwrap();
                let v = (v - bounds.start) * 255.0 / range;
                v as u8
            })
            .collect()
    }

    #[test]
    fn test_scale_to_u8_exact_matches_oracle() {
        let lengths = [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, 129];
        let bounds_list = [
            0.0..0.0,
            -1.0..-1.0,
            0.0..255.0,
            -1.234_567_89..2.345_678_91,
            -10.0..-2.5,
            -1e300..1e300,
            0.0..1e-30,
        ];

        // f64 adversarial + random sweep
        let f64_specials = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            -1e308,
            1e308,
            -1e-30,
            1e-30,
            0.5,
            1.5,
            84.999_999_999_999_99,
            85.0,
            85.000_000_000_000_01,
            254.999_999_999_999_97,
            255.0,
            255.5,
            -1000.0,
            1000.0,
        ];
        for bounds in &bounds_list {
            assert_eq!(
                scale_to_u8::<Float64Type>(&f64_specials, bounds),
                scale_to_u8_oracle::<Float64Type>(&f64_specials, bounds),
                "f64 specials mismatch for bounds={bounds:?}"
            );
            for &len in &lengths {
                let data: Vec<f64> = (0..len)
                    .map(|i| {
                        let t = ((i.wrapping_mul(2654435761) & 0xffff) as f64) / 65535.0;
                        if bounds.start == bounds.end {
                            bounds.start + t
                        } else {
                            // Span slightly outside [start, end] to exercise saturation too.
                            let span = bounds.end - bounds.start;
                            bounds.start + (t * 1.2 - 0.1) * span
                        }
                    })
                    .collect();
                assert_eq!(
                    scale_to_u8::<Float64Type>(&data, bounds),
                    scale_to_u8_oracle::<Float64Type>(&data, bounds),
                    "f64 len={len} mismatch for bounds={bounds:?}"
                );
            }
        }

        // f32 adversarial + random sweep
        let f32_specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0_f32,
            0.0_f32,
            -1e30_f32,
            1e30_f32,
            -1e-30_f32,
            1e-30_f32,
            0.5_f32,
            1.5_f32,
            85.0_f32,
            255.0_f32,
            255.5_f32,
            -1000.0_f32,
            1000.0_f32,
        ];
        for bounds in &bounds_list {
            assert_eq!(
                scale_to_u8::<Float32Type>(&f32_specials, bounds),
                scale_to_u8_oracle::<Float32Type>(&f32_specials, bounds),
                "f32 specials mismatch for bounds={bounds:?}"
            );
            for &len in &lengths {
                let data: Vec<f32> = (0..len)
                    .map(|i| {
                        let t = ((i.wrapping_mul(2654435761) & 0xffff) as f64) / 65535.0;
                        let val = if bounds.start == bounds.end {
                            bounds.start + t
                        } else {
                            let span = bounds.end - bounds.start;
                            bounds.start + (t * 1.2 - 0.1) * span
                        };
                        val as f32
                    })
                    .collect();
                assert_eq!(
                    scale_to_u8::<Float32Type>(&data, bounds),
                    scale_to_u8_oracle::<Float32Type>(&data, bounds),
                    "f32 len={len} mismatch for bounds={bounds:?}"
                );
            }
        }

        // f16 adversarial + random sweep
        let f16_specials = [
            f16::NAN,
            f16::INFINITY,
            f16::NEG_INFINITY,
            f16::NEG_ZERO,
            f16::ZERO,
            f16::from_f32(-10.0),
            f16::from_f32(0.5),
            f16::from_f32(1.5),
            f16::from_f32(255.0),
            f16::from_f32(1000.0),
        ];
        for bounds in &bounds_list {
            assert_eq!(
                scale_to_u8::<Float16Type>(&f16_specials, bounds),
                scale_to_u8_oracle::<Float16Type>(&f16_specials, bounds),
                "f16 specials mismatch for bounds={bounds:?}"
            );
            for &len in &lengths {
                let data: Vec<f16> = (0..len)
                    .map(|i| f16::from_f32((i as f32) * 0.25 - 4.0))
                    .collect();
                assert_eq!(
                    scale_to_u8::<Float16Type>(&data, bounds),
                    scale_to_u8_oracle::<Float16Type>(&data, bounds),
                    "f16 len={len} mismatch for bounds={bounds:?}"
                );
            }
        }
    }
}
