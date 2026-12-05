// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use std::cmp::Ordering;
use std::convert::TryFrom;
use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;

use crate::Error;
use crate::error::Result;

use ethnum::U256;
use ethnum::i256;
use num_traits::AsPrimitive;
use num_traits::Bounded;
use ordered_float::OrderedFloat;
use serde::de;
use serde::de::Deserialize;
use serde::de::Deserializer;
use serde::de::Visitor;
use serde::ser::Serialize;
use serde::ser::Serializer;

// Pre-calculate powers of 10 for common scales to avoid repeated computation
const I128_POWERS_OF_10: [i128; 39] = [
    1,
    10,
    100,
    1000,
    10000,
    100000,
    1000000,
    10000000,
    100000000,
    1000000000,
    10000000000,
    100000000000,
    1000000000000,
    10000000000000,
    100000000000000,
    1000000000000000,
    10000000000000000,
    100000000000000000,
    1000000000000000000,
    10000000000000000000,
    100000000000000000000,
    1000000000000000000000,
    10000000000000000000000,
    100000000000000000000000,
    1000000000000000000000000,
    10000000000000000000000000,
    100000000000000000000000000,
    1000000000000000000000000000,
    10000000000000000000000000000,
    100000000000000000000000000000,
    1000000000000000000000000000000,
    10000000000000000000000000000000,
    100000000000000000000000000000000,
    1000000000000000000000000000000000,
    10000000000000000000000000000000000,
    100000000000000000000000000000000000,
    1000000000000000000000000000000000000,
    10000000000000000000000000000000000000,
    100000000000000000000000000000000000000,
];

/// Represents a decimal number with 64-bit precision.
///
/// This structure stores a decimal value as an integer with a scale factor,
/// allowing for precise representation of decimal numbers without floating-point errors.
/// The scale indicates how many decimal places the value has (e.g., scale=2 means 2 decimal places).
#[derive(Debug, Clone)]
pub struct Decimal64 {
    /// Number of decimal places (e.g., 2 for values like 123.45)
    pub scale: u8,
    /// The actual value, scaled by 10^scale (e.g., 12345 for 123.45 with scale=2)
    pub value: i64,
}

impl Decimal64 {
    /// Converts the decimal value to a floating-point representation.
    ///
    /// This is useful when you need to perform floating-point operations,
    /// but note that it may introduce precision loss inherent to floating-point arithmetic.
    pub(crate) fn to_float64(&self) -> f64 {
        let div = 10_f64.powi(self.scale as i32);
        self.value as f64 / div
    }
}

/// Represents a decimal number with 128-bit precision.
///
/// Similar to Decimal64 but with a larger range, this structure can represent
/// very large decimal numbers with high precision, suitable for financial calculations
/// and other domains requiring exact decimal arithmetic beyond 64-bit limits.
#[derive(Debug, Clone)]
pub struct Decimal128 {
    /// Number of decimal places
    pub scale: u8,
    /// The actual value, scaled by 10^scale
    pub value: i128,
}

impl Decimal128 {
    /// Converts the decimal value to a floating-point representation.
    ///
    /// Note that for very large values, this conversion may lose precision
    /// as f64 has limited precision compared to i128.
    pub(crate) fn to_float64(&self) -> f64 {
        let div = 10_f64.powi(self.scale as i32);
        self.value as f64 / div
    }
}

/// Represents a decimal number with 256-bit precision.
///
/// This structure provides the highest level of precision for decimal numbers,
/// capable of representing extremely large values with exact decimal precision.
/// Useful for cryptographic applications, high-precision scientific calculations,
/// or any domain requiring arithmetic beyond 128-bit precision.
#[derive(Debug, Clone)]
pub struct Decimal256 {
    /// Number of decimal places
    pub scale: u8,
    /// The actual value, scaled by 10^scale
    pub value: i256,
}

impl Decimal256 {
    /// Converts the decimal value to a floating-point representation.
    ///
    /// For extremely large values, significant precision loss may occur
    /// as f64 has much lower precision than i256.
    pub(crate) fn to_float64(&self) -> f64 {
        let div = 10_f64.powi(self.scale as i32);
        self.value.as_f64() / div
    }
}

/// Represents a JSON number with multiple possible internal representations.
///
/// This enum provides a unified type for JSON numbers while supporting various
/// internal representations to optimize for different use cases:
/// - Integer types (signed/unsigned) for whole numbers
/// - Floating-point for scientific notation or fractional values
/// - Decimal types for exact decimal representation with different precision levels
///
/// The parser automatically selects the most appropriate representation based on
/// the input value's characteristics, allowing for both performance and precision.
#[derive(Debug, Clone)]
pub enum Number {
    /// 64-bit signed integer, suitable for most whole numbers
    Int64(i64),
    /// 64-bit unsigned integer, for large positive whole numbers
    UInt64(u64),
    /// 64-bit floating-point, for scientific notation and approximate decimals
    Float64(f64),
    /// 64-bit decimal with exact precision, for financial calculations
    Decimal64(Decimal64),
    /// 128-bit decimal with extended precision, for larger exact decimals
    Decimal128(Decimal128),
    /// 256-bit decimal with maximum precision, for extremely large exact decimals
    Decimal256(Decimal256),
}

impl<'de> Deserialize<'de> for Number {
    /// Deserializes a JSON number into the Number enum.
    ///
    /// This implementation supports deserialization from JSON integers and floats.
    /// It automatically selects the most suitable internal representation based on the input value.
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct NumberVisitor;

        impl Visitor<'_> for NumberVisitor {
            type Value = Number;

            /// Returns a string describing the expected input format.
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a number (int64, uint64, or float64)")
            }

            /// Visits an i64 value and returns a Number::Int64 variant.
            fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Number::Int64(v))
            }

            /// Visits a u64 value and returns a Number::UInt64 variant.
            fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Number::UInt64(v))
            }

            /// Visits an f64 value and returns a Number::Float64 variant.
            fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(Number::Float64(v))
            }
        }
        deserializer.deserialize_any(NumberVisitor)
    }
}

impl Serialize for Number {
    /// Serializes the Number enum into a JSON number.
    ///
    /// This implementation supports serialization to JSON integers and floats.
    /// Decimal types are converted to f64.
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Int64(v) => serializer.serialize_i64(*v),
            Self::UInt64(v) => serializer.serialize_u64(*v),
            Self::Float64(v) => serializer.serialize_f64(*v),
            Self::Decimal64(_) | Self::Decimal128(_) | Self::Decimal256(_) => {
                let (value, scale) = match self {
                    Self::Decimal64(v) => (v.value as f64, v.scale as i32),
                    Self::Decimal128(v) => (v.value as f64, v.scale as i32),
                    Self::Decimal256(v) => (v.value.as_f64(), v.scale as i32),
                    _ => unreachable!(),
                };
                let scaled_value = value / 10f64.powi(scale);
                serializer.serialize_f64(scaled_value)
            }
        }
    }
}

impl Number {
    /// Returns the i64 representation of the number, if possible.
    ///
    /// Decimal values are converted only when their fractional part is zero.
    /// Floating-point values are converted only when they already represent an
    /// integer value. This method returns `None` if the value cannot be
    /// represented as an `i64`.
    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int64(v) => Some(*v),
            Self::UInt64(v) => {
                if *v <= i64::MAX as u64 {
                    Some(*v as i64)
                } else {
                    None
                }
            }
            Self::Float64(v) => exact_float_to_int(*v),
            Self::Decimal64(v) => exact_decimal_i128(v.value as i128, v.scale)
                .and_then(|value| i64::try_from(value).ok()),
            Self::Decimal128(v) => {
                exact_decimal_i128(v.value, v.scale).and_then(|value| i64::try_from(value).ok())
            }
            Self::Decimal256(v) => {
                exact_decimal_i256(v.value, v.scale).and_then(|value| i64::try_from(value).ok())
            }
        }
    }

    /// Returns the i128 representation of the number after rounding if needed.
    ///
    /// Decimal and floating-point values are rounded to the nearest integer
    /// before conversion. This method returns `None` if the rounded value
    /// cannot be represented as an `i128`.
    pub(crate) fn to_i128(&self) -> Option<i128> {
        match self {
            Self::Int64(v) => Some(*v as i128),
            Self::UInt64(v) => Some(*v as i128),
            Self::Float64(v) => round_float_to_int(*v),
            Self::Decimal64(v) => round_decimal_i128(v.value as i128, v.scale),
            Self::Decimal128(v) => round_decimal_i128(v.value, v.scale),
            Self::Decimal256(v) => {
                round_decimal_i256(v.value, v.scale).and_then(|value| i128::try_from(value).ok())
            }
        }
    }

    /// Returns the i64 representation of the number after rounding if needed.
    ///
    /// Decimal and floating-point values are rounded to the nearest integer
    /// before conversion. This method returns `None` if the rounded value
    /// cannot be represented as an `i64`.
    pub(crate) fn to_i64(&self) -> Option<i64> {
        self.to_i128().and_then(|value| i64::try_from(value).ok())
    }

    /// Returns the f64 representation of the number.
    ///
    /// This method always returns a value, but may lose precision for very large numbers.
    pub(crate) fn as_f64(&self) -> f64 {
        match self {
            Self::Int64(v) => *v as f64,
            Self::UInt64(v) => *v as f64,
            Self::Float64(v) => *v,
            Self::Decimal64(v) => v.to_float64(),
            Self::Decimal128(v) => v.to_float64(),
            Self::Decimal256(v) => v.to_float64(),
        }
    }

    /// Returns the negation of the number.
    ///
    /// This method returns an error if the negation would overflow.
    pub(crate) fn neg(&self) -> Result<Self> {
        match self {
            Self::Int64(v) => exact_i128(-i128::from(*v)),
            Self::UInt64(v) => exact_i128(-i128::from(*v)),
            Self::Float64(v) => Ok(Self::Float64(*v * -1.0)),
            Self::Decimal64(v) => {
                let value = v
                    .value
                    .checked_neg()
                    .ok_or_else(|| Error::Message("Decimal64 overflow".to_string()))?;
                Ok(Self::Decimal64(Decimal64 {
                    scale: v.scale,
                    value,
                }))
            }
            Self::Decimal128(v) => {
                let value = v
                    .value
                    .checked_neg()
                    .ok_or_else(|| Error::Message("Decimal128 overflow".to_string()))?;
                Ok(Self::Decimal128(Decimal128 {
                    scale: v.scale,
                    value,
                }))
            }
            Self::Decimal256(v) => {
                let Some(neg_value) = v.value.checked_neg() else {
                    return Err(Error::Message("Decimal256 overflow".to_string()));
                };
                let neg_dec = Decimal256 {
                    scale: v.scale,
                    value: neg_value,
                };
                Ok(Self::Decimal256(neg_dec))
            }
        }
    }

    /// Returns the sum of the number and another number.
    ///
    /// This method returns an error if the sum would overflow.
    pub(crate) fn add(&self, other: Self) -> Result<Self> {
        match (self, other) {
            (Self::Int64(a), Self::Int64(b)) => exact_i128(i128::from(*a) + i128::from(b)),
            (Self::UInt64(a), Self::UInt64(b)) => a
                .checked_add(b)
                .map(Number::UInt64)
                .ok_or(Error::Message("UInt64 overflow".to_string())),
            (Self::Int64(a), Self::UInt64(b)) => {
                if *a < 0 {
                    // The sum of a negative i64 and a u64 always fits i64 or
                    // u64; widening to i128 avoids the wrapping `as i64`
                    // narrowing for u64 values above i64::MAX.
                    fit_i128(i128::from(*a) + i128::from(b))
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                } else {
                    (*a as u64)
                        .checked_add(b)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::UInt64(a), Self::Int64(b)) => {
                if b < 0 {
                    fit_i128(i128::from(*a) + i128::from(b))
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                } else {
                    a.checked_add(b as u64)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::Float64(a), Self::Float64(b)) => Ok(Self::Float64(a + b)),
            (a, b) => {
                let a_float = a.as_f64();
                let b_float = b.as_f64();
                Ok(Self::Float64(a_float + b_float))
            }
        }
    }

    /// Returns the difference of the number and another number.
    ///
    /// This method returns an error if the difference would overflow.
    pub(crate) fn sub(&self, other: Self) -> Result<Self> {
        match (self, other) {
            (Self::Int64(a), Self::Int64(b)) => exact_i128(i128::from(*a) - i128::from(b)),
            // Both u64 and i64 fit i128: compute the exact difference and
            // re-fit it, instead of narrowing operands through `as i64`
            // casts that wrap for u64 values above i64::MAX.
            (Self::UInt64(a), Self::UInt64(b)) => exact_i128(i128::from(*a) - i128::from(b)),
            (Self::Int64(a), Self::UInt64(b)) => exact_i128(i128::from(*a) - i128::from(b)),
            (Self::UInt64(a), Self::Int64(b)) => exact_i128(i128::from(*a) - i128::from(b)),
            (Self::Float64(a), Self::Float64(b)) => Ok(Self::Float64(a - b)),
            (a, b) => {
                let a_float = a.as_f64();
                let b_float = b.as_f64();
                Ok(Self::Float64(a_float - b_float))
            }
        }
    }

    /// Returns the product of the number and another number.
    ///
    /// This method returns an error if the product would overflow.
    pub(crate) fn mul(&self, other: Self) -> Result<Self> {
        match (self, other) {
            (Self::Int64(a), Self::Int64(b)) => exact_i128(i128::from(*a) * i128::from(b)),
            (Self::UInt64(a), Self::UInt64(b)) => a
                .checked_mul(b)
                .map(Number::UInt64)
                .ok_or(Error::Message("UInt64 overflow".to_string())),
            (Self::Int64(a), Self::UInt64(b)) => {
                if *a < 0 {
                    // Multiply in i128 instead of narrowing a u64 above
                    // i64::MAX through a wrapping `as i64` cast.
                    i128::from(*a)
                        .checked_mul(i128::from(b))
                        .and_then(fit_i128)
                        .ok_or(Error::Message("Int64 overflow".to_string()))
                } else {
                    (*a as u64)
                        .checked_mul(b)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::UInt64(a), Self::Int64(b)) => {
                if b < 0 {
                    i128::from(*a)
                        .checked_mul(i128::from(b))
                        .and_then(fit_i128)
                        .ok_or(Error::Message("Int64 overflow".to_string()))
                } else {
                    a.checked_mul(b as u64)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::Float64(a), Self::Float64(b)) => Ok(Self::Float64(a * b)),
            (a, b) => {
                let a_float = a.as_f64();
                let b_float = b.as_f64();
                Ok(Self::Float64(a_float * b_float))
            }
        }
    }

    /// Returns the quotient of the number and another number.
    ///
    /// This method returns an error if the divisor is zero.
    pub(crate) fn div(&self, other: Self) -> Result<Self> {
        let a_float = self.as_f64();
        let b_float = other.as_f64();
        if b_float == 0.0 {
            return Err(Error::Message("Division by zero".to_string()));
        }
        Ok(Self::Float64(a_float / b_float))
    }

    /// Returns the remainder of the number divided by another number.
    ///
    /// This method returns an error if the divisor is zero.
    pub(crate) fn rem(&self, other: Self) -> Result<Self> {
        match (self, other) {
            (Self::Int64(a), Self::Int64(b)) => {
                if b == 0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                // wrapping_rem returns the exact 0 for i64::MIN % -1.
                Ok(Self::Int64(a.wrapping_rem(b)))
            }
            (Self::UInt64(a), Self::UInt64(b)) => {
                if b == 0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                a.checked_rem(b)
                    .map(Number::UInt64)
                    .ok_or(Error::Message("UInt64 overflow".to_string()))
            }
            (Self::Int64(a), Self::UInt64(b)) => {
                if b == 0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                if *a < 0 {
                    // The truncated remainder lies in [a, 0], so it fits i64;
                    // narrowing b above i64::MAX through `as i64` would wrap.
                    fit_i128(i128::from(*a) % i128::from(b))
                        .ok_or(Error::Message("Int64 overflow".to_string()))
                } else {
                    (*a as u64)
                        .checked_rem(b)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::UInt64(a), Self::Int64(b)) => {
                if b == 0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                if b < 0 {
                    // Compute in i128 instead of narrowing a through a wrapping
                    // `as i64` cast; the remainder is below |b| <= 2^63.
                    exact_i128(i128::from(*a) % i128::from(b))
                } else {
                    a.checked_rem(b as u64)
                        .map(Number::UInt64)
                        .ok_or(Error::Message("UInt64 overflow".to_string()))
                }
            }
            (Self::Float64(a), Self::Float64(b)) => {
                if b == 0.0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                Ok(Self::Float64(a % b))
            }
            (a, b) => {
                let a_float = a.as_f64();
                let b_float = b.as_f64();
                if b_float == 0.0 {
                    return Err(Error::Message("Division by zero".to_string()));
                }
                Ok(Self::Float64(a_float % b_float))
            }
        }
    }
}

/// Maps an exact `i128` integer to the `Number` domain that holds it:
/// `Int64` when it fits `i64`, else `UInt64` when it is non-negative and
/// fits `u64`, else `None`.
fn fit_i128(value: i128) -> Option<Number> {
    i64::try_from(value)
        .map(Number::Int64)
        .or_else(|_| u64::try_from(value).map(Number::UInt64))
        .ok()
}

/// Like [`fit_i128`], but reports which end of the integer domain `value` overflowed.
fn exact_i128(value: i128) -> Result<Number> {
    fit_i128(value).ok_or_else(|| {
        let domain = if value < 0 { "Int64" } else { "UInt64" };
        Error::Message(format!("{domain} overflow"))
    })
}

fn exact_float_to_int<T>(value: f64) -> Option<T>
where
    T: Bounded + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    if !value.is_finite() || value.fract() != 0.0 {
        return None;
    }

    if fits_float_target_range::<T>(value) {
        Some(value.as_())
    } else {
        None
    }
}

fn round_float_to_int<T>(value: f64) -> Option<T>
where
    T: Bounded + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    if !value.is_finite() {
        return None;
    }

    let rounded = value.round();
    if fits_float_target_range::<T>(rounded) {
        Some(rounded.as_())
    } else {
        None
    }
}

// Use a half-open range so the positive bound can be expressed as `-min` for
// signed integers, which avoids relying on an imprecise `MAX as f64`.
#[inline]
fn fits_float_target_range<T>(value: f64) -> bool
where
    T: Bounded + AsPrimitive<f64>,
{
    let lower = T::min_value().as_();
    let upper_exclusive = if lower < 0.0 {
        -lower
    } else {
        T::max_value().as_() + 1.0
    };

    value >= lower && value < upper_exclusive
}

fn exact_decimal_i128(value: i128, scale: u8) -> Option<i128> {
    if scale == 0 {
        return Some(value);
    }

    let Some(divisor) = I128_POWERS_OF_10.get(scale as usize) else {
        return if value == 0 { Some(0) } else { None };
    };

    if value % divisor == 0 {
        Some(value / divisor)
    } else {
        None
    }
}

fn round_decimal_i128(value: i128, scale: u8) -> Option<i128> {
    if scale == 0 {
        return Some(value);
    }

    let Some(divisor) = I128_POWERS_OF_10.get(scale as usize) else {
        // 10^scale no longer fits in i128, so any i128-backed decimal rounds to 0.
        return Some(0);
    };

    let quotient = value / divisor;
    let remainder = value % divisor;
    let abs_remainder = remainder.unsigned_abs();
    let divisor = *divisor as u128;
    let round_up = abs_remainder >= divisor - abs_remainder;

    if !round_up {
        Some(quotient)
    } else if value >= 0 {
        quotient.checked_add(1)
    } else {
        quotient.checked_sub(1)
    }
}

#[inline]
fn signed_i256_from_abs(abs: U256, negative: bool) -> Option<i256> {
    let value = i256::try_from(abs).ok()?;
    if negative {
        i256::ZERO.checked_sub(value)
    } else {
        Some(value)
    }
}

fn exact_decimal_i256(value: i256, scale: u8) -> Option<i256> {
    if scale == 0 {
        return Some(value);
    }

    let Some(divisor) = U256::new(10).checked_pow(scale as u32) else {
        return if value == i256::ZERO {
            Some(i256::ZERO)
        } else {
            None
        };
    };

    let negative = value < i256::ZERO;
    let abs_value = value.unsigned_abs();
    let quotient = abs_value / divisor;
    let remainder = abs_value % divisor;
    if remainder != U256::ZERO {
        return None;
    }

    signed_i256_from_abs(quotient, negative)
}

fn round_decimal_i256(value: i256, scale: u8) -> Option<i256> {
    if scale == 0 {
        return Some(value);
    }

    let Some(divisor) = U256::new(10).checked_pow(scale as u32) else {
        // 10^scale exceeds the i256 range by enough that the rounded result is always 0.
        return Some(i256::ZERO);
    };

    let negative = value < i256::ZERO;
    let abs_value = value.unsigned_abs();
    let quotient = abs_value / divisor;
    let remainder = abs_value % divisor;
    let round_up = remainder >= divisor - remainder;
    let rounded = if round_up {
        quotient.checked_add(U256::new(1))?
    } else {
        quotient
    };

    signed_i256_from_abs(rounded, negative)
}

impl Default for Number {
    /// Returns the default value for the Number enum.
    ///
    /// The default value is Number::UInt64(0).
    #[inline]
    fn default() -> Self {
        Self::UInt64(0)
    }
}

impl PartialEq for Number {
    /// Returns true if the number is equal to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl PartialEq<&Self> for Number {
    /// Returns true if the number is equal to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn eq(&self, other: &&Self) -> bool {
        self.eq(*other)
    }
}

impl PartialEq<Number> for &Number {
    /// Returns true if the number is equal to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn eq(&self, other: &Number) -> bool {
        (*self).eq(other)
    }
}

impl Eq for Number {}

impl PartialOrd for Number {
    /// Returns the ordering of the number compared to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialOrd<&Self> for Number {
    /// Returns the ordering of the number compared to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn partial_cmp(&self, other: &&Self) -> Option<Ordering> {
        self.partial_cmp(*other)
    }
}

impl PartialOrd<Number> for &Number {
    /// Returns the ordering of the number compared to another number.
    ///
    /// This method compares the numbers using their internal representations.
    #[inline]
    fn partial_cmp(&self, other: &Number) -> Option<Ordering> {
        (*self).partial_cmp(other)
    }
}

impl Ord for Number {
    /// Returns the ordering of the number compared to another number.
    ///
    /// This method implements precise comparison between different number types:
    /// - When comparing decimal types with other types, it converts the non-decimal type
    ///   to a decimal representation to preserve precision
    /// - When comparing between decimal types of different precision, it upgrades the lower
    ///   precision decimal to match the higher precision one
    /// - Only falls back to floating-point comparison as a last resort
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            // Same type comparisons - use native comparison
            (Self::Int64(l), Self::Int64(r)) => l.cmp(r),
            (Self::UInt64(l), Self::UInt64(r)) => l.cmp(r),
            (Self::Float64(l), Self::Float64(r)) => OrderedFloat(*l).cmp(&OrderedFloat(*r)),
            (Self::Decimal64(l), Self::Decimal64(r)) => {
                // Compare decimal values with the same scale
                if l.scale == r.scale {
                    l.value.cmp(&r.value)
                } else {
                    // Adjust scales to match for proper comparison
                    if let Some((l_val, r_val)) =
                        adjust_decimal_scales(l.value as i128, l.scale, r.value as i128, r.scale)
                    {
                        l_val.cmp(&r_val)
                    } else {
                        let l = OrderedFloat(self.as_f64());
                        let r = OrderedFloat(other.as_f64());
                        l.cmp(&r)
                    }
                }
            }
            (Self::Decimal128(l), Self::Decimal128(r)) => {
                // Compare decimal values with the same scale
                if l.scale == r.scale {
                    l.value.cmp(&r.value)
                } else {
                    // Adjust scales to match for proper comparison
                    if let Some((l_val, r_val)) =
                        adjust_decimal_scales(l.value, l.scale, r.value, r.scale)
                    {
                        l_val.cmp(&r_val)
                    } else {
                        let l = OrderedFloat(self.as_f64());
                        let r = OrderedFloat(other.as_f64());
                        l.cmp(&r)
                    }
                }
            }
            (Self::Decimal256(l), Self::Decimal256(r)) => {
                // Compare decimal values with the same scale
                if l.scale == r.scale {
                    l.value.cmp(&r.value)
                } else {
                    // For i256 comparison with different scales, we need to adjust manually
                    let scale_diff = l.scale as i32 - r.scale as i32;
                    if scale_diff > 0 {
                        // l has more decimal places, scale up r
                        let scale_factor = i256::from(10).pow(scale_diff as u32);
                        if let Some(r_val) = r.value.checked_mul(scale_factor) {
                            return l.value.cmp(&r_val);
                        }
                    } else {
                        // r has more decimal places, scale up l
                        let scale_factor = i256::from(10).pow((-scale_diff) as u32);
                        if let Some(l_val) = l.value.checked_mul(scale_factor) {
                            return l_val.cmp(&r.value);
                        }
                    }
                    // multiply overflow, fallback to used float compare
                    let l = OrderedFloat(self.as_f64());
                    let r = OrderedFloat(other.as_f64());
                    l.cmp(&r)
                }
            }

            // Integer to integer comparisons
            (Self::Int64(l), Self::UInt64(r)) => {
                if *l < 0 {
                    Ordering::Less
                } else {
                    (*l as u64).cmp(r)
                }
            }
            (Self::UInt64(l), Self::Int64(r)) => {
                if *r < 0 {
                    Ordering::Greater
                } else {
                    l.cmp(&(*r as u64))
                }
            }

            // Decimal64 comparisons with other types
            (Self::Decimal64(_), Self::Int64(r)) => {
                // Convert Int64 to Decimal64 with scale 0
                let r_decimal = Decimal64 {
                    scale: 0,
                    value: *r,
                };
                self.cmp(&Self::Decimal64(r_decimal))
            }
            (Self::Int64(l), Self::Decimal64(_)) => {
                // Convert Int64 to Decimal64 with scale 0
                let l_decimal = Decimal64 {
                    scale: 0,
                    value: *l,
                };
                Self::Decimal64(l_decimal).cmp(other)
            }
            (Self::Decimal64(_), Self::UInt64(r)) => {
                // Check if the value fits in i64
                if *r <= i64::MAX as u64 {
                    // Convert UInt64 to Decimal64 with scale 0
                    let r_decimal = Decimal64 {
                        scale: 0,
                        value: *r as i64,
                    };
                    self.cmp(&Self::Decimal64(r_decimal))
                } else {
                    // If it doesn't fit, Convert UInt64 to Decimal128 with scale 0
                    let r_decimal = Decimal128 {
                        scale: 0,
                        value: *r as i128,
                    };
                    self.cmp(&Self::Decimal128(r_decimal))
                }
            }
            (Self::UInt64(l), Self::Decimal64(_)) => {
                // Check if the value fits in i64
                if *l <= i64::MAX as u64 {
                    // Convert UInt64 to Decimal64 with scale 0
                    let l_decimal = Decimal64 {
                        scale: 0,
                        value: *l as i64,
                    };
                    Self::Decimal64(l_decimal).cmp(other)
                } else {
                    // If it doesn't fit, Convert UInt64 to Decimal128 with scale 0
                    let l_decimal = Decimal128 {
                        scale: 0,
                        value: *l as i128,
                    };
                    Self::Decimal128(l_decimal).cmp(other)
                }
            }

            // Decimal128 comparisons with other types
            (Self::Decimal128(_), Self::Int64(r)) => {
                // Convert Int64 to Decimal128 with scale 0
                let r_decimal = Decimal128 {
                    scale: 0,
                    value: *r as i128,
                };
                self.cmp(&Self::Decimal128(r_decimal))
            }
            (Self::Int64(l), Self::Decimal128(_)) => {
                // Convert Int64 to Decimal128 with scale 0
                let l_decimal = Decimal128 {
                    scale: 0,
                    value: *l as i128,
                };
                Self::Decimal128(l_decimal).cmp(other)
            }
            (Self::Decimal128(_), Self::UInt64(r)) => {
                // Convert UInt64 to Decimal128 with scale 0
                let r_decimal = Decimal128 {
                    scale: 0,
                    value: *r as i128,
                };
                self.cmp(&Self::Decimal128(r_decimal))
            }
            (Self::UInt64(l), Self::Decimal128(_)) => {
                // Convert UInt64 to Decimal128 with scale 0
                let l_decimal = Decimal128 {
                    scale: 0,
                    value: *l as i128,
                };
                Self::Decimal128(l_decimal).cmp(other)
            }

            // Decimal256 comparisons with other types
            (Self::Decimal256(_), Self::Int64(r)) => {
                // Convert Int64 to Decimal256 with scale 0
                let r_decimal = Decimal256 {
                    scale: 0,
                    value: i256::from(*r),
                };
                self.cmp(&Self::Decimal256(r_decimal))
            }
            (Self::Int64(l), Self::Decimal256(_)) => {
                // Convert Int64 to Decimal256 with scale 0
                let l_decimal = Decimal256 {
                    scale: 0,
                    value: i256::from(*l),
                };
                Self::Decimal256(l_decimal).cmp(other)
            }
            (Self::Decimal256(_), Self::UInt64(r)) => {
                // Convert UInt64 to Decimal256 with scale 0
                let r_decimal = Decimal256 {
                    scale: 0,
                    value: i256::from(*r),
                };
                self.cmp(&Self::Decimal256(r_decimal))
            }
            (Self::UInt64(l), Self::Decimal256(_)) => {
                // Convert UInt64 to Decimal256 with scale 0
                let l_decimal = Decimal256 {
                    scale: 0,
                    value: i256::from(*l),
                };
                Self::Decimal256(l_decimal).cmp(other)
            }

            // Cross-decimal comparisons - upgrade to the higher precision
            (Self::Decimal64(l), Self::Decimal128(_)) => {
                // Upgrade Decimal64 to Decimal128
                let l_decimal = Decimal128 {
                    scale: l.scale,
                    value: l.value as i128,
                };
                Self::Decimal128(l_decimal).cmp(other)
            }
            (Self::Decimal128(_), Self::Decimal64(r)) => {
                // Upgrade Decimal64 to Decimal128
                let r_decimal = Decimal128 {
                    scale: r.scale,
                    value: r.value as i128,
                };
                self.cmp(&Self::Decimal128(r_decimal))
            }
            (Self::Decimal64(l), Self::Decimal256(_)) => {
                // Upgrade Decimal64 to Decimal256
                let l_decimal = Decimal256 {
                    scale: l.scale,
                    value: i256::from(l.value),
                };
                Self::Decimal256(l_decimal).cmp(other)
            }
            (Self::Decimal256(_), Self::Decimal64(r)) => {
                // Upgrade Decimal64 to Decimal256
                let r_decimal = Decimal256 {
                    scale: r.scale,
                    value: i256::from(r.value),
                };
                self.cmp(&Self::Decimal256(r_decimal))
            }
            (Self::Decimal128(l), Self::Decimal256(_)) => {
                // Upgrade Decimal128 to Decimal256
                let l_decimal = Decimal256 {
                    scale: l.scale,
                    value: i256::from(l.value),
                };
                Self::Decimal256(l_decimal).cmp(other)
            }
            (Self::Decimal256(_), Self::Decimal128(r)) => {
                // Upgrade Decimal128 to Decimal256
                let r_decimal = Decimal256 {
                    scale: r.scale,
                    value: i256::from(r.value),
                };
                self.cmp(&Self::Decimal256(r_decimal))
            }

            // Fall back to float comparison for any other combinations
            (_, _) => {
                let l = OrderedFloat(self.as_f64());
                let r = OrderedFloat(other.as_f64());
                l.cmp(&r)
            }
        }
    }
}

/// Helper function to adjust decimal scales for comparison
///
/// Given two decimal values with potentially different scales,
/// this function adjusts them to have the same scale for accurate comparison.
fn adjust_decimal_scales(
    l_val: i128,
    l_scale: u8,
    r_val: i128,
    r_scale: u8,
) -> Option<(i128, i128)> {
    let scale_diff = l_scale as i32 - r_scale as i32;

    match scale_diff.cmp(&0) {
        Ordering::Greater => {
            // l has more decimal places, scale up r
            let scale_factor = 10_i128.pow(scale_diff as u32);
            let r_val = r_val.checked_mul(scale_factor)?;
            Some((l_val, r_val))
        }
        Ordering::Less => {
            // r has more decimal places, scale up l
            let scale_factor = 10_i128.pow((-scale_diff) as u32);
            let l_val = l_val.checked_mul(scale_factor)?;
            Some((l_val, r_val))
        }
        Ordering::Equal => {
            // Same scale, no adjustment needed
            Some((l_val, r_val))
        }
    }
}

impl Display for Number {
    /// Formats the number as a string.
    ///
    /// This method returns a string representation of the number in its internal format.
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        match self {
            Self::Int64(v) => {
                let mut buffer = itoa::Buffer::new();
                let s = buffer.format(*v);
                write!(f, "{}", s)
            }
            Self::UInt64(v) => {
                let mut buffer = itoa::Buffer::new();
                let s = buffer.format(*v);
                write!(f, "{}", s)
            }
            Self::Float64(v) => {
                let mut buffer = zmij::Buffer::new();
                let s = buffer.format(*v);
                write!(f, "{}", s)
            }
            Self::Decimal64(v) => {
                let mut digits = itoa::Buffer::new();
                write_decimal(
                    f,
                    v.value < 0,
                    digits.format(v.value.unsigned_abs()),
                    v.scale,
                )
            }
            Self::Decimal128(v) => {
                let mut digits = itoa::Buffer::new();
                write_decimal(
                    f,
                    v.value < 0,
                    digits.format(v.value.unsigned_abs()),
                    v.scale,
                )
            }
            Self::Decimal256(v) => {
                let mut digits = [0u8; U256_DIGITS];
                write_decimal(
                    f,
                    v.value < i256::ZERO,
                    u256_digits(&mut digits, v.value.unsigned_abs())?,
                    v.scale,
                )
            }
        }
    }
}

/// The decimal digits of a 256-bit magnitude: at most 77.
const U256_DIGITS: usize = 80;

/// Writes `±digits / 10^scale` as plain decimal text: a `-` for a negative
/// value, the integer digits and, for a nonzero scale, a `.` and exactly
/// `scale` fractional digits, so a value of `-5` at scale 3 writes `-0.005`.
///
/// Any scale is written, even one beyond the precision of the type: stored
/// bytes carry the scale as a plain byte.
fn write_decimal(
    f: &mut impl std::fmt::Write,
    negative: bool,
    digits: &str,
    scale: u8,
) -> std::fmt::Result {
    const ZEROS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
    let scale = usize::from(scale);
    if negative {
        f.write_char('-')?;
    }
    if scale == 0 {
        return f.write_str(digits);
    }
    if digits.len() > scale {
        let (integer, fraction) = digits.split_at(digits.len() - scale);
        f.write_str(integer)?;
        f.write_char('.')?;
        return f.write_str(fraction);
    }
    f.write_str("0.")?;
    let mut zeros = scale - digits.len();
    while zeros > 0 {
        let n = zeros.min(ZEROS.len());
        f.write_str(&ZEROS[..n])?;
        zeros -= n;
    }
    f.write_str(digits)
}

/// Writes the decimal digits of `magnitude` into `buf`, on the stack, and
/// returns them.
///
/// The magnitude is taken apart in remainders of 10^19, five of which cover
/// 10^95: a 256-bit value has at most 77 digits. Cutting the high part off
/// with a division by 10^38 and narrowing it to 128 bits instead lost the
/// leading digits of every value above about 1.7 * 10^76.
fn u256_digits(
    buf: &mut [u8; U256_DIGITS],
    magnitude: U256,
) -> std::result::Result<&str, std::fmt::Error> {
    let base = U256::from(10_000_000_000_000_000_000u64);
    let mut chunks = [0u64; 5];
    let mut rest = magnitude;
    for chunk in &mut chunks {
        let (quotient, remainder) = rest.div_rem(base);
        *chunk = remainder.as_u128() as u64;
        rest = quotient;
    }
    let mut itoa_buf = itoa::Buffer::new();
    let mut pos = 0;
    // The most significant nonzero chunk is written without padding; an all
    // zero magnitude is written by its last chunk alone, one `0` rather than
    // a chunk padded out to 19 digits.
    let chunks = &chunks[..chunks
        .iter()
        .rposition(|chunk| *chunk != 0)
        .map_or(1, |first| first + 1)];
    for (i, chunk) in chunks.iter().rev().enumerate() {
        let text = itoa_buf.format(*chunk);
        let padding = if i == 0 { 0 } else { 19 - text.len() };
        for _ in 0..padding {
            buf[pos] = b'0';
            pos += 1;
        }
        buf[pos..pos + text.len()].copy_from_slice(text.as_bytes());
        pos += text.len();
    }
    std::str::from_utf8(&buf[..pos]).map_err(|_| std::fmt::Error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn test_number_comparison() {
        // Test same type comparisons
        assert_eq!(Number::Int64(10).cmp(&Number::Int64(5)), Ordering::Greater);
        assert_eq!(Number::Int64(5).cmp(&Number::Int64(10)), Ordering::Less);
        assert_eq!(Number::Int64(5).cmp(&Number::Int64(5)), Ordering::Equal);

        assert_eq!(
            Number::UInt64(10).cmp(&Number::UInt64(5)),
            Ordering::Greater
        );
        assert_eq!(Number::UInt64(5).cmp(&Number::UInt64(10)), Ordering::Less);
        assert_eq!(Number::UInt64(5).cmp(&Number::UInt64(5)), Ordering::Equal);

        assert_eq!(
            Number::Float64(10.0).cmp(&Number::Float64(5.0)),
            Ordering::Greater
        );
        assert_eq!(
            Number::Float64(5.0).cmp(&Number::Float64(10.0)),
            Ordering::Less
        );
        assert_eq!(
            Number::Float64(5.0).cmp(&Number::Float64(5.0)),
            Ordering::Equal
        );

        // Test int64 and uint64 comparisons
        assert_eq!(Number::Int64(10).cmp(&Number::UInt64(5)), Ordering::Greater);
        assert_eq!(Number::Int64(5).cmp(&Number::UInt64(10)), Ordering::Less);
        assert_eq!(Number::Int64(5).cmp(&Number::UInt64(5)), Ordering::Equal);
        assert_eq!(Number::Int64(-5).cmp(&Number::UInt64(5)), Ordering::Less);

        assert_eq!(Number::UInt64(10).cmp(&Number::Int64(5)), Ordering::Greater);
        assert_eq!(Number::UInt64(5).cmp(&Number::Int64(10)), Ordering::Less);
        assert_eq!(Number::UInt64(5).cmp(&Number::Int64(5)), Ordering::Equal);
        assert_eq!(Number::UInt64(5).cmp(&Number::Int64(-5)), Ordering::Greater);

        // Test decimal64 comparisons with same scale
        let d1 = Decimal64 {
            scale: 2,
            value: 1234,
        }; // 12.34
        let d2 = Decimal64 {
            scale: 2,
            value: 5678,
        }; // 56.78
        assert_eq!(
            Number::Decimal64(d1.clone()).cmp(&Number::Decimal64(d2.clone())),
            Ordering::Less
        );
        assert_eq!(
            Number::Decimal64(d2).cmp(&Number::Decimal64(d1.clone())),
            Ordering::Greater
        );
        assert_eq!(
            Number::Decimal64(d1.clone()).cmp(&Number::Decimal64(d1.clone())),
            Ordering::Equal
        );

        // Test decimal64 comparisons with different scales
        let d3 = Decimal64 {
            scale: 3,
            value: 12340,
        }; // 12.340
        assert_eq!(
            Number::Decimal64(d1.clone()).cmp(&Number::Decimal64(d3)),
            Ordering::Equal
        );

        let d4 = Decimal64 {
            scale: 1,
            value: 123,
        }; // 12.3
        assert_eq!(
            Number::Decimal64(d1).cmp(&Number::Decimal64(d4)),
            Ordering::Greater
        );

        // Test decimal128 comparisons
        let d5 = Decimal128 {
            scale: 2,
            value: 1234,
        }; // 12.34
        let d6 = Decimal128 {
            scale: 2,
            value: 5678,
        }; // 56.78
        assert_eq!(
            Number::Decimal128(d5).cmp(&Number::Decimal128(d6)),
            Ordering::Less
        );

        // Test decimal256 comparisons
        let d7 = Decimal256 {
            scale: 2,
            value: i256::from(1234),
        }; // 12.34
        let d8 = Decimal256 {
            scale: 2,
            value: i256::from(5678),
        }; // 56.78
        assert_eq!(
            Number::Decimal256(d7).cmp(&Number::Decimal256(d8)),
            Ordering::Less
        );

        // Test int64 to decimal64 comparisons
        assert_eq!(
            Number::Int64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 0,
                value: 12
            })),
            Ordering::Equal
        );
        assert_eq!(
            Number::Int64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 1,
                value: 120
            })),
            Ordering::Equal
        );
        assert_eq!(
            Number::Int64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 1,
                value: 121
            })),
            Ordering::Less
        );
        assert_eq!(
            Number::Int64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 1,
                value: 119
            })),
            Ordering::Greater
        );

        // Test uint64 to decimal64 comparisons
        assert_eq!(
            Number::UInt64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 0,
                value: 12
            })),
            Ordering::Equal
        );
        assert_eq!(
            Number::UInt64(12).cmp(&Number::Decimal64(Decimal64 {
                scale: 1,
                value: 120
            })),
            Ordering::Equal
        );

        // Test float64 to decimal64 comparisons
        assert_eq!(
            Number::Float64(12.34).cmp(&Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1234
            })),
            Ordering::Equal
        );
        assert_eq!(
            Number::Float64(12.34).cmp(&Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1235
            })),
            Ordering::Less
        );

        // Test cross-decimal comparisons
        // Decimal64 vs Decimal128
        assert_eq!(
            Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1234
            })
            .cmp(&Number::Decimal128(Decimal128 {
                scale: 2,
                value: 1234
            })),
            Ordering::Equal
        );
        assert_eq!(
            Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1234
            })
            .cmp(&Number::Decimal128(Decimal128 {
                scale: 2,
                value: 5678
            })),
            Ordering::Less
        );

        // Decimal64 vs Decimal256
        assert_eq!(
            Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1234
            })
            .cmp(&Number::Decimal256(Decimal256 {
                scale: 2,
                value: i256::from(1234)
            })),
            Ordering::Equal
        );

        // Decimal128 vs Decimal256
        assert_eq!(
            Number::Decimal128(Decimal128 {
                scale: 2,
                value: 1234
            })
            .cmp(&Number::Decimal256(Decimal256 {
                scale: 2,
                value: i256::from(1234)
            })),
            Ordering::Equal
        );

        // Test with different scales across decimal types
        assert_eq!(
            Number::Decimal64(Decimal64 {
                scale: 2,
                value: 1234
            })
            .cmp(&Number::Decimal128(Decimal128 {
                scale: 3,
                value: 12340
            })),
            Ordering::Equal
        );

        // Test edge cases
        // Very large numbers
        let large_int = i64::MAX;
        let large_uint = u64::MAX;
        let large_decimal = Decimal128 {
            scale: 0,
            value: i128::from(large_int),
        };

        assert_eq!(
            Number::Int64(large_int).cmp(&Number::Decimal128(large_decimal.clone())),
            Ordering::Equal
        );
        assert_eq!(
            Number::Decimal128(large_decimal.clone()).cmp(&Number::Int64(large_int)),
            Ordering::Equal
        );

        assert_eq!(
            Number::UInt64(large_uint).cmp(&Number::Decimal128(large_decimal.clone())),
            Ordering::Greater
        );
        assert_eq!(
            Number::Decimal128(large_decimal).cmp(&Number::UInt64(large_uint)),
            Ordering::Less
        );

        // Negative numbers
        let neg_int = -100;
        let neg_decimal = Decimal64 {
            scale: 0,
            value: -100,
        };

        assert_eq!(
            Number::Int64(neg_int).cmp(&Number::Decimal64(neg_decimal.clone())),
            Ordering::Equal
        );
        assert_eq!(
            Number::Decimal64(neg_decimal).cmp(&Number::UInt64(100)),
            Ordering::Less
        );

        // Zero values
        assert_eq!(Number::Int64(0).cmp(&Number::UInt64(0)), Ordering::Equal);
        assert_eq!(
            Number::Int64(0).cmp(&Number::Decimal64(Decimal64 { scale: 0, value: 0 })),
            Ordering::Equal
        );
        assert_eq!(
            Number::Int64(0).cmp(&Number::Decimal64(Decimal64 { scale: 5, value: 0 })),
            Ordering::Equal
        );
    }

    #[test]
    fn test_exact_integer_casts() {
        let decimal64 = Number::Decimal64(Decimal64 {
            scale: 1,
            value: 1230,
        });
        assert_eq!(decimal64.as_i64(), Some(123));

        let decimal128 = Number::Decimal128(Decimal128 {
            scale: 1,
            value: 1230,
        });
        assert_eq!(decimal128.as_i64(), Some(123));

        let negative_decimal128 = Number::Decimal128(Decimal128 {
            scale: 1,
            value: -1230,
        });
        assert_eq!(negative_decimal128.as_i64(), Some(-123));

        let non_integer_decimal64 = Number::Decimal64(Decimal64 {
            scale: 1,
            value: 1234,
        });
        assert_eq!(non_integer_decimal64.as_i64(), None);

        let decimal256 = Number::Decimal256(Decimal256 {
            scale: 1,
            value: i256::from(1230),
        });
        assert_eq!(decimal256.as_i64(), Some(123));

        let float = Number::Float64(123.0);
        assert_eq!(float.as_i64(), Some(123));

        let non_integer_float = Number::Float64(123.1);
        assert_eq!(non_integer_float.as_i64(), None);
    }

    #[test]
    fn test_rounded_integer_casts() {
        let decimal128 = Number::Decimal128(Decimal128 {
            scale: 1,
            value: 1235,
        });
        assert_eq!(decimal128.to_i128(), Some(124));
        assert_eq!(decimal128.to_i64(), Some(124));

        let negative_decimal128 = Number::Decimal128(Decimal128 {
            scale: 1,
            value: -1235,
        });
        assert_eq!(negative_decimal128.to_i128(), Some(-124));
        assert_eq!(negative_decimal128.to_i64(), Some(-124));

        let small_negative_decimal64 = Number::Decimal64(Decimal64 {
            scale: 1,
            value: -4,
        });
        assert_eq!(small_negative_decimal64.to_i64(), Some(0));

        let decimal256 = Number::Decimal256(Decimal256 {
            scale: 1,
            value: i256::from(1234),
        });
        assert_eq!(decimal256.to_i128(), Some(123));
        assert_eq!(decimal256.to_i64(), Some(123));

        let float = Number::Float64(123.4);
        assert_eq!(float.to_i128(), Some(123));
        assert_eq!(float.to_i64(), Some(123));

        let half_up = Number::Float64(123.5);
        assert_eq!(half_up.to_i128(), Some(124));
        assert_eq!(half_up.to_i64(), Some(124));

        let negative_half_up = Number::Float64(-123.5);
        assert_eq!(negative_half_up.to_i128(), Some(-124));
        assert_eq!(negative_half_up.to_i64(), Some(-124));

        let small_negative = Number::Float64(-0.4);
        assert_eq!(small_negative.to_i64(), Some(0));

        let nan = Number::Float64(f64::NAN);
        assert_eq!(nan.to_i128(), None);
        assert_eq!(nan.to_i64(), None);

        let inf = Number::Float64(f64::INFINITY);
        assert_eq!(inf.to_i128(), None);
        assert_eq!(inf.to_i64(), None);

        let large = Number::Float64(1e100);
        assert_eq!(large.to_i128(), None);
        assert_eq!(large.to_i64(), None);

        let i64_upper_bound = Number::Float64(-(i64::MIN as f64));
        assert_eq!(i64_upper_bound.to_i64(), None);

        let overflowing_decimal128 = Number::Decimal128(Decimal128 {
            scale: 1,
            value: i128::from(i64::MAX) * 10 + 5,
        });
        assert_eq!(overflowing_decimal128.to_i64(), None);
    }

    #[test]
    fn test_add_mixed_int64_uint64() {
        // A u64 operand above i64::MAX must not be narrowed through `as i64`:
        // the exact sum of a negative i64 and a u64 always fits i64 or u64.
        assert_eq!(
            Number::Int64(-1).add(Number::UInt64(u64::MAX)).unwrap(),
            Number::UInt64(18446744073709551614)
        );
        assert_eq!(
            Number::UInt64(u64::MAX).add(Number::Int64(-1)).unwrap(),
            Number::UInt64(18446744073709551614)
        );
        // The narrowed operand wraps to a negative i64 and the sum overflows,
        // while the exact sum fits i64.
        assert!(matches!(
            Number::Int64(-10).add(Number::UInt64(9223372036854775809)),
            Ok(Number::Int64(9223372036854775799))
        ));
    }

    #[test]
    fn test_int64_mul_rem_bounds() {
        assert!(matches!(
            Number::Int64(i64::MIN).mul(Number::Int64(-1)),
            Ok(Number::UInt64(9223372036854775808))
        ));
        assert!(matches!(
            Number::Int64(-5).mul(Number::Int64(3)),
            Ok(Number::Int64(-15))
        ));
        let err = Number::Int64(i64::MIN).mul(Number::Int64(2)).unwrap_err();
        assert!(
            matches!(&err, Error::Message(m) if m == "Int64 overflow"),
            "{err:?}"
        );
        let err = Number::Int64(i64::MIN)
            .mul(Number::Int64(i64::MIN))
            .unwrap_err();
        assert!(
            matches!(&err, Error::Message(m) if m == "UInt64 overflow"),
            "{err:?}"
        );
        // A positive i64 result above i64::MAX fits u64.
        assert!(matches!(
            Number::Int64(1).sub(Number::Int64(i64::MIN)),
            Ok(Number::UInt64(9223372036854775809))
        ));
        assert!(matches!(
            Number::Int64(i64::MAX).add(Number::Int64(1)),
            Ok(Number::UInt64(9223372036854775808))
        ));
        assert!(matches!(
            Number::Int64(-2).add(Number::Int64(3)),
            Ok(Number::Int64(1))
        ));
        assert!(matches!(
            Number::Int64(i64::MIN).rem(Number::Int64(-1)),
            Ok(Number::Int64(0))
        ));
        assert!(matches!(
            Number::UInt64(10).rem(Number::Int64(-3)),
            Ok(Number::Int64(1))
        ));
    }

    #[test]
    fn test_neg_integer_bounds() {
        assert!(matches!(
            Number::UInt64(9223372036854775808).neg(),
            Ok(Number::Int64(i64::MIN))
        ));
        assert!(matches!(
            Number::Int64(i64::MIN).neg(),
            Ok(Number::UInt64(9223372036854775808))
        ));
        assert!(matches!(Number::Int64(-5).neg(), Ok(Number::Int64(5))));
        assert!(matches!(Number::UInt64(5).neg(), Ok(Number::Int64(-5))));
        let err = Number::UInt64(9223372036854775809).neg().unwrap_err();
        assert!(
            matches!(&err, Error::Message(m) if m == "Int64 overflow"),
            "{err:?}"
        );
    }

    #[test]
    fn test_sub_mixed_int64_uint64() {
        // Narrowing u64 operands above i64::MAX through `as i64` returned 0
        // for both of these instead of failing.
        let err = Number::Int64(-1).sub(Number::UInt64(u64::MAX)).unwrap_err();
        assert!(
            matches!(&err, Error::Message(m) if m == "Int64 overflow"),
            "{err:?}"
        );
        let err = Number::UInt64(u64::MAX).sub(Number::Int64(-1)).unwrap_err();
        assert!(
            matches!(&err, Error::Message(m) if m == "UInt64 overflow"),
            "{err:?}"
        );
        assert!(matches!(
            Number::UInt64(9223372036854775808).sub(Number::Int64(-1)),
            Ok(Number::UInt64(9223372036854775809))
        ));
        assert!(matches!(
            Number::UInt64(0).sub(Number::UInt64(9223372036854775808)),
            Ok(Number::Int64(i64::MIN))
        ));
    }

    #[test]
    fn test_mul_mixed_int64_uint64() {
        // A u64 operand above i64::MAX must not be narrowed through `as i64`.
        assert_eq!(
            Number::Int64(-1)
                .mul(Number::UInt64(9223372036854775808))
                .unwrap(),
            Number::Int64(i64::MIN)
        );
        assert_eq!(
            Number::UInt64(9223372036854775808)
                .mul(Number::Int64(-1))
                .unwrap(),
            Number::Int64(i64::MIN)
        );
        assert!(Number::Int64(-1).mul(Number::UInt64(u64::MAX)).is_err());
        assert!(Number::UInt64(u64::MAX).mul(Number::Int64(2)).is_err());
    }

    #[test]
    fn test_rem_mixed_int64_uint64() {
        // Truncated remainders keep the dividend's sign, and a u64 operand
        // above i64::MAX must not be narrowed through `as i64`.
        assert_eq!(
            Number::Int64(-5).rem(Number::UInt64(u64::MAX)).unwrap(),
            Number::Int64(-5)
        );
        assert_eq!(
            Number::UInt64(u64::MAX).rem(Number::Int64(-2)).unwrap(),
            Number::Int64(1)
        );
        // |i64::MIN| < u64::MAX, so the remainder is the dividend itself and
        // must not take the i64::MIN % -1 overflow path.
        assert_eq!(
            Number::Int64(i64::MIN)
                .rem(Number::UInt64(u64::MAX))
                .unwrap(),
            Number::Int64(i64::MIN)
        );
        // |i64::MIN| == 2^63, so this one divides exactly.
        assert!(matches!(
            Number::Int64(i64::MIN).rem(Number::UInt64(9223372036854775808)),
            Ok(Number::Int64(0))
        ));
    }

    #[test]
    fn test_decimal_display_at_the_bounds() {
        let d64 = |value: i64, scale: u8| Number::Decimal64(Decimal64 { scale, value });
        let d128 = |value: i128, scale: u8| Number::Decimal128(Decimal128 { scale, value });
        let d256 = |value: i256, scale: u8| Number::Decimal256(Decimal256 { scale, value });

        assert_eq!(d64(1234, 2).to_string(), "12.34");
        assert_eq!(d64(-5, 5).to_string(), "-0.00005");
        assert_eq!(d64(0, 3).to_string(), "0.000");
        assert_eq!(d64(0, 0).to_string(), "0");
        assert_eq!(d64(-100, 0).to_string(), "-100");

        assert_eq!(
            d128(i128::MIN, 1).to_string(),
            "-17014118346046923173168730371588410572.8"
        );
        assert_eq!(d128(1, 38).to_string(), format!("0.{}1", "0".repeat(37)));
        assert_eq!(d128(1, 39).to_string(), format!("0.{}1", "0".repeat(38)));
        assert_eq!(d64(1, 255).to_string(), format!("0.{}1", "0".repeat(254)));

        let wide = i256::from(1i128) << 127;
        let huge = wide * i256::from(10u8).pow(38u32);
        assert_eq!(
            d256(huge, 0).to_string(),
            format!("170141183460469231731687303715884105728{}", "0".repeat(38))
        );
        assert_eq!(
            d256(-huge, 38).to_string(),
            format!(
                "-170141183460469231731687303715884105728.{}",
                "0".repeat(38)
            )
        );
        assert_eq!(
            d256(i256::MIN, 0).to_string(),
            "-57896044618658097711785492504343953926634992332820282019728792003956564819968"
        );
        assert_eq!(
            d256(i256::from(1), 77).to_string(),
            format!("0.{}1", "0".repeat(76))
        );
        assert_eq!(
            d256(i256::from(1), 200).to_string(),
            format!("0.{}1", "0".repeat(199))
        );

        // A zero coefficient writes one `0` before the fraction rather than a
        // chunk padded out to 19 digits, so the text stays a valid JSON
        // number instead of carrying leading zeros.
        assert_eq!(d256(i256::ZERO, 0).to_string(), "0");
        assert_eq!(d256(i256::ZERO, 3).to_string(), "0.000");
        assert_eq!(
            d256(i256::ZERO, 77).to_string(),
            format!("0.{}", "0".repeat(77))
        );
    }

    /// A decimal is written as plain text for any scale and coefficient the
    /// type can hold. The most negative coefficient is written with one minus,
    /// a scale past the precision is written with the zeros it needs, and a
    /// 256-bit coefficient keeps all of its digits.
    /// Negating the most negative coefficient overflows; the method documents
    /// an error for that, as the 256-bit arm already returned.
    #[test]
    fn test_neg_of_the_most_negative_decimal_is_an_error() {
        let error = Number::Decimal64(Decimal64 {
            scale: 0,
            value: i64::MIN,
        })
        .neg()
        .unwrap_err();
        assert_eq!(error.to_string(), "Decimal64 overflow");

        let error = Number::Decimal128(Decimal128 {
            scale: 2,
            value: i128::MIN,
        })
        .neg()
        .unwrap_err();
        assert_eq!(error.to_string(), "Decimal128 overflow");

        let error = Number::Decimal256(Decimal256 {
            scale: 0,
            value: i256::MIN,
        })
        .neg()
        .unwrap_err();
        assert_eq!(error.to_string(), "Decimal256 overflow");

        assert_eq!(
            Number::Decimal64(Decimal64 {
                scale: 1,
                value: i64::MIN + 1
            })
            .neg()
            .unwrap(),
            Number::Decimal64(Decimal64 {
                scale: 1,
                value: i64::MAX
            })
        );
    }
}
