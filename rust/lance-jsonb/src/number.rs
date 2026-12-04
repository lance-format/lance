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

// Pre-calculate leading zeros to avoid repeated computation
const LEADING_ZEROS: [&str; 38] = [
    "",
    "0",
    "00",
    "000",
    "0000",
    "00000",
    "000000",
    "0000000",
    "00000000",
    "000000000",
    "0000000000",
    "00000000000",
    "000000000000",
    "0000000000000",
    "00000000000000",
    "000000000000000",
    "0000000000000000",
    "00000000000000000",
    "000000000000000000",
    "0000000000000000000",
    "00000000000000000000",
    "000000000000000000000",
    "0000000000000000000000",
    "00000000000000000000000",
    "000000000000000000000000",
    "0000000000000000000000000",
    "00000000000000000000000000",
    "000000000000000000000000000",
    "0000000000000000000000000000",
    "00000000000000000000000000000",
    "000000000000000000000000000000",
    "0000000000000000000000000000000",
    "00000000000000000000000000000000",
    "000000000000000000000000000000000",
    "0000000000000000000000000000000000",
    "00000000000000000000000000000000000",
    "000000000000000000000000000000000000",
    "0000000000000000000000000000000000000",
];

const I128_SCALE: usize = 38;

static I256_DIVIDE_SCALE: std::sync::LazyLock<i256> =
    std::sync::LazyLock::new(|| i256::from(100000000000000000000000000000000000000_i128));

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

/// How far `as_f64` may fall from a decimal's exact value, relative to its
/// magnitude. Rounding the coefficient, the power of ten and the division
/// each cost about one ulp, and a power of ten computed by repeated
/// multiplication adds a few more. `1e-12` is roughly four thousand ulps —
/// far more than that bound, and still below any difference a caller
/// distinguishes.
const AS_F64_RELATIVE_ERROR: f64 = 1e-12;

impl Number {
    /// Returns an integer or a decimal narrower than `Decimal256` as
    /// `(value, scale)`, its value being `value / 10^scale`.
    fn as_scaled_i128(&self) -> Option<(i128, u8)> {
        match self {
            Self::Int64(v) => Some((i128::from(*v), 0)),
            Self::UInt64(v) => Some((i128::from(*v), 0)),
            Self::Decimal64(d) => Some((i128::from(d.value), d.scale)),
            Self::Decimal128(d) => Some((d.value, d.scale)),
            Self::Float64(_) | Self::Decimal256(_) => None,
        }
    }

    /// Returns an integer or a decimal as `(value, scale)`, its value being
    /// `value / 10^scale`.
    fn as_scaled_i256(&self) -> Option<(i256, u8)> {
        match self {
            Self::Decimal256(d) => Some((d.value, d.scale)),
            Self::Float64(_) => None,
            _ => self
                .as_scaled_i128()
                .map(|(value, scale)| (i256::from(value), scale)),
        }
    }

    /// Compares this integer or decimal with `float`.
    ///
    /// `as_f64` rounds the coefficient and the division separately, so it can
    /// miss the exact value by a few ulps: `9_007_199_254_740_995 / 10` comes
    /// out as `900_719_925_474_099.6`, although the exact value is
    /// `900_719_925_474_099.5`. The order it reports is therefore only taken
    /// when the two floats are farther apart than that error; near-equal
    /// values, and anything that rounds to `float` itself, take the exact
    /// comparison.
    fn cmp_with_float(&self, float: f64) -> Ordering {
        if float.is_nan() {
            return Ordering::Less;
        }
        if float.is_infinite() {
            return self.as_f64().partial_cmp(&float).unwrap_or(Ordering::Less);
        }
        let approx = self.as_f64();
        let margin = AS_F64_RELATIVE_ERROR * approx.abs().max(float.abs());
        match approx.partial_cmp(&float) {
            Some(order) if (approx - float).abs() > margin => order,
            _ => self.cmp_exact(&Self::Float64(float)),
        }
    }

    /// Compares two numbers by their exact values, taking a float as its
    /// shortest decimal.
    ///
    /// This is slower than the comparisons in `cmp`, which use it only where
    /// they cannot decide: decimals whose rescaled values overflow, and
    /// numbers too close to the float they are compared with for `as_f64` to
    /// tell which side of it they fall on. Two floats compare as floats,
    /// which orders them the same way.
    fn cmp_exact(&self, other: &Self) -> Ordering {
        if let (Self::Float64(l), Self::Float64(r)) = (self, other) {
            return OrderedFloat(*l).cmp(&OrderedFloat(*r));
        }
        match (ExactDecimal::new(self), ExactDecimal::new(other)) {
            (Some(l), Some(r)) => l.cmp(&r),
            // Only non-finite floats have no decimal, and `cmp_with_float`
            // orders those without coming here.
            _ => OrderedFloat(self.as_f64()).cmp(&OrderedFloat(other.as_f64())),
        }
    }
}

impl Ord for Number {
    /// Returns the ordering of the number compared to another number.
    ///
    /// Integers and decimals compare by their exact values. A float compares
    /// as the shortest decimal that parses back to it, so the float `0.1`
    /// equals the decimal `0.1`. `NaN` is greater than every other number and
    /// equal to itself, as in `OrderedFloat`.
    ///
    /// Each number thus orders by one exact value, which keeps the order
    /// transitive. Converting integers and decimals to `f64` to compare them
    /// with floats did not: `2^53 + 1` equaled the float `2^53`, which equals
    /// `2^53`, though `2^53 + 1 > 2^53`.
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Int64(l), Self::Int64(r)) => l.cmp(r),
            (Self::UInt64(l), Self::UInt64(r)) => l.cmp(r),
            (Self::Int64(l), Self::UInt64(r)) => match u64::try_from(*l) {
                Ok(l) => l.cmp(r),
                Err(_) => Ordering::Less,
            },
            (Self::UInt64(l), Self::Int64(r)) => match u64::try_from(*r) {
                Ok(r) => l.cmp(&r),
                Err(_) => Ordering::Greater,
            },
            (Self::Decimal64(l), Self::Decimal64(r)) if l.scale == r.scale => l.value.cmp(&r.value),
            (Self::Decimal128(l), Self::Decimal128(r)) if l.scale == r.scale => {
                l.value.cmp(&r.value)
            }
            (Self::Decimal256(l), Self::Decimal256(r)) if l.scale == r.scale => {
                l.value.cmp(&r.value)
            }
            (Self::Float64(l), Self::Float64(r)) => OrderedFloat(*l).cmp(&OrderedFloat(*r)),
            (Self::Float64(l), _) => other.cmp_with_float(*l).reverse(),
            (_, Self::Float64(r)) => self.cmp_with_float(*r),
            // Integers and decimals compare as `value / 10^scale` in the
            // narrowest type that holds both, or exactly if rescaling
            // overflows.
            _ => match (self.as_scaled_i128(), other.as_scaled_i128()) {
                (Some((l, l_scale)), Some((r, r_scale))) => {
                    match adjust_decimal_scales(l, l_scale, r, r_scale) {
                        Some((l, r)) => l.cmp(&r),
                        None => self.cmp_exact(other),
                    }
                }
                _ => match (self.as_scaled_i256(), other.as_scaled_i256()) {
                    (Some((l, l_scale)), Some((r, r_scale))) => {
                        match adjust_decimal256_scales(l, l_scale, r, r_scale) {
                            Some((l, r)) => l.cmp(&r),
                            None => self.cmp_exact(other),
                        }
                    }
                    // A float is matched above, so this arm sees two of
                    // `i256` scale; it is kept total rather than `unreachable!`.
                    _ => self.cmp_exact(other),
                },
            },
        }
    }
}

/// A finite number as its exact value `(-1)^negative * magnitude / 10^scale`.
struct ExactDecimal {
    negative: bool,
    magnitude: U256,
    /// 0 to 255 for decimals. Floats range from -292, for
    /// `1.7976931348623157e308`, to under 340, for the smallest floats.
    scale: i32,
}

impl ExactDecimal {
    /// Returns the exact value of `number`, or `None` for `NaN` and the
    /// infinities.
    fn new(number: &Number) -> Option<Self> {
        let (negative, magnitude, scale) = match number {
            Number::Int64(v) => (*v < 0, U256::from(v.unsigned_abs()), 0),
            Number::UInt64(v) => (false, U256::from(*v), 0),
            Number::Decimal64(d) => (d.value < 0, U256::from(d.value.unsigned_abs()), d.scale),
            Number::Decimal128(d) => (d.value < 0, U256::from(d.value.unsigned_abs()), d.scale),
            Number::Decimal256(d) => (d.value < i256::ZERO, d.value.unsigned_abs(), d.scale),
            Number::Float64(v) => return Self::from_f64(*v),
        };
        Some(Self {
            negative,
            magnitude,
            scale: i32::from(scale),
        })
    }

    /// Returns the shortest decimal that parses back to `value`, which is
    /// the text `zmij` writes, or `None` for `NaN` and the infinities.
    fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        // Below 2^53 an integral float is an exact integer, which is its own
        // shortest decimal; `zmij` would write the same digits.
        if value.fract() == 0.0 && value.abs() < (1u64 << f64::MANTISSA_DIGITS) as f64 {
            return Some(Self {
                negative: value.is_sign_negative(),
                magnitude: U256::from(value.abs() as u64),
                scale: 0,
            });
        }
        let mut buf = zmij::Buffer::new();
        // An optional `-`, digits with an optional `.` fraction, and an
        // optional exponent: `0.1`, `123.0`, `1e+300`, `-5e-324`. There are
        // at most 17 significant digits, so the mantissa fits a `u128`.
        let text = buf.format_finite(value).as_bytes();
        let (negative, text) = match text.split_first() {
            Some((b'-', rest)) => (true, rest),
            _ => (false, text),
        };
        let (digits, exponent) = match text.iter().position(|&b| b == b'e') {
            Some(e) => (&text[..e], &text[e + 1..]),
            None => (text, &[][..]),
        };
        let mut mantissa = 0u128;
        let mut scale = 0i32;
        let mut in_fraction = false;
        for &b in digits {
            if b == b'.' {
                in_fraction = true;
            } else {
                mantissa = mantissa * 10 + u128::from(b - b'0');
                scale += i32::from(in_fraction);
            }
        }
        let (exponent_negative, exponent_digits) = match exponent.split_first() {
            Some((b'-', rest)) => (true, rest),
            Some((b'+', rest)) => (false, rest),
            _ => (false, exponent),
        };
        let exponent = exponent_digits
            .iter()
            .fold(0i32, |e, &b| e * 10 + i32::from(b - b'0'));
        if exponent_negative {
            scale += exponent;
        } else {
            scale -= exponent;
        }
        Some(Self {
            negative,
            magnitude: U256::from(mantissa),
            scale,
        })
    }

    /// Compares the magnitudes by bringing both to the larger scale.
    fn cmp_magnitude(&self, other: &Self) -> Ordering {
        if self.scale == other.scale {
            return self.magnitude.cmp(&other.magnitude);
        }
        let scale = self.scale.max(other.scale);
        let rescale = |d: &Self| {
            let mut wide = WideUint::new(d.magnitude);
            wide.mul_pow10(scale.abs_diff(d.scale));
            wide
        };
        rescale(self).cmp(&rescale(other))
    }
}

impl PartialOrd for ExactDecimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExactDecimal {
    fn cmp(&self, other: &Self) -> Ordering {
        // -1, 0 or 1; zero has either sign, as for `-0.0`.
        let sign = |d: &Self| match (d.magnitude == U256::ZERO, d.negative) {
            (true, _) => 0,
            (false, true) => -1,
            (false, false) => 1,
        };
        let (l, r) = (sign(self), sign(other));
        if l != r || l == 0 {
            return l.cmp(&r);
        }
        let order = self.cmp_magnitude(other);
        if l < 0 { order.reverse() } else { order }
    }
}

impl PartialEq for ExactDecimal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ExactDecimal {}

/// A 2048-bit unsigned integer, in 64-bit limbs stored most significant
/// first, so the derived `Ord` compares by value.
///
/// That fits every rescaled magnitude in `ExactDecimal::cmp_magnitude`, which
/// compares a float with an integer or decimal, or two decimals, but never two
/// floats. The largest is a float mantissa below 2^57 times 10^547, between
/// scales -292 and 255, which is below 2^1875. Decimal magnitudes are below
/// 2^256 and need at most 10^340, which gives below 2^1386.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct WideUint([u64; 32]);

impl WideUint {
    fn new(value: U256) -> Self {
        let (high, low) = value.into_words();
        let mut limbs = [0; 32];
        limbs[28..].copy_from_slice(&[
            (high >> 64) as u64,
            high as u64,
            (low >> 64) as u64,
            low as u64,
        ]);
        Self(limbs)
    }

    fn mul_small(&mut self, factor: u64) {
        let mut carry = 0u128;
        for limb in self.0.iter_mut().rev() {
            let product = u128::from(*limb) * u128::from(factor) + carry;
            *limb = product as u64;
            carry = product >> 64;
        }
        debug_assert_eq!(carry, 0, "WideUint overflow");
    }

    fn mul_pow10(&mut self, mut exponent: u32) {
        const POW10_19: u64 = 10_000_000_000_000_000_000;
        while exponent >= 19 {
            self.mul_small(POW10_19);
            exponent -= 19;
        }
        if exponent > 0 {
            self.mul_small(10_u64.pow(exponent));
        }
    }
}

/// Brings two `i128` decimals to the larger scale, or returns `None` if that
/// overflows.
fn adjust_decimal_scales(
    l_val: i128,
    l_scale: u8,
    r_val: i128,
    r_scale: u8,
) -> Option<(i128, i128)> {
    // `10^diff` fits an `i128` up to 38, the end of the table.
    let rescale = |value: i128, diff: u8| {
        I128_POWERS_OF_10
            .get(usize::from(diff))
            .and_then(|factor| value.checked_mul(*factor))
    };
    match l_scale.cmp(&r_scale) {
        Ordering::Greater => Some((l_val, rescale(r_val, l_scale - r_scale)?)),
        Ordering::Less => Some((rescale(l_val, r_scale - l_scale)?, r_val)),
        Ordering::Equal => Some((l_val, r_val)),
    }
}

/// Brings two `i256` decimals to the larger scale, or returns `None` if that
/// overflows.
fn adjust_decimal256_scales(
    l_val: i256,
    l_scale: u8,
    r_val: i256,
    r_scale: u8,
) -> Option<(i256, i256)> {
    let rescale = |value: i256, diff: u8| value.checked_mul(pow10_i256(diff)?);
    match l_scale.cmp(&r_scale) {
        Ordering::Greater => Some((l_val, rescale(r_val, l_scale - r_scale)?)),
        Ordering::Less => Some((rescale(l_val, r_scale - l_scale)?, r_val)),
        Ordering::Equal => Some((l_val, r_val)),
    }
}

/// Returns `10^exponent` if it fits an `i256`, which holds up to `10^76`.
///
/// Powers up to `10^38` come from `I128_POWERS_OF_10`, and larger ones take a
/// single multiplication by `10^38`; `checked_pow` multiplies once per bit of
/// the exponent.
fn pow10_i256(exponent: u8) -> Option<i256> {
    let exponent = usize::from(exponent);
    let max = I128_POWERS_OF_10.len() - 1;
    match exponent.checked_sub(max) {
        None | Some(0) => Some(i256::from(I128_POWERS_OF_10[exponent])),
        Some(rest) => {
            let rest = *I128_POWERS_OF_10.get(rest)?;
            Some(i256::from(I128_POWERS_OF_10[max]) * i256::from(rest))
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
            Self::Decimal64(v) => format_decimal_i128(f, v.value as i128, v.scale as usize),
            Self::Decimal128(v) => format_decimal_i128(f, v.value, v.scale as usize),
            Self::Decimal256(v) => format_decimal_i256(f, v.value, v.scale as usize),
        }
    }
}

/// Helper function to format a decimal i128 value to a formatter without string allocations
///
/// This function efficiently formats a decimal number with the following optimizations:
/// 1. Uses stack-allocated buffers instead of heap allocations
/// 2. Handles the sign separately to simplify the formatting logic
/// 3. Uses the fast itoa library for integer-to-string conversion
/// 4. Pre-computed zero strings for padding fractional parts
fn format_decimal_i128(
    f: &mut impl std::fmt::Write,
    value: i128,
    scale: usize,
) -> std::fmt::Result {
    let mut itoa_buf = itoa::Buffer::new();
    if scale == 0 {
        f.write_str(itoa_buf.format(value))
    } else {
        // Handle negative numbers by writing the minus sign and working with absolute value
        let value = if value < 0 {
            f.write_str("-")?;
            -value
        } else {
            value
        };
        let pow_scale = I128_POWERS_OF_10[scale];
        // Split the value into integer and fractional parts
        let integer_part = value / pow_scale;
        f.write_str(itoa_buf.format(integer_part))?;
        f.write_str(".")?;

        // Format the fractional part with leading zeros if needed
        let fractional_part = (value % pow_scale).abs();
        let fractional_str = itoa_buf.format(fractional_part);

        let leading_zeros_count = scale - fractional_str.len();
        if leading_zeros_count > 0 {
            let zeros = LEADING_ZEROS[leading_zeros_count];
            f.write_str(zeros)?;
        }
        f.write_str(fractional_str)
    }
}

/// Formats a decimal i256 value to a formatter without heap allocations.
///
/// This function efficiently formats a 256-bit decimal number with the specified scale
/// (number of decimal places) by splitting it into high and low 128-bit parts.
fn format_decimal_i256(
    f: &mut impl std::fmt::Write,
    value: i256,
    scale: usize,
) -> std::fmt::Result {
    // Handle negative values by writing the minus sign and negating the value
    let value = if value < i256::ZERO {
        f.write_str("-")?;
        -value
    } else {
        value
    };

    // Split the i256 value into high and low parts for easier formatting
    let high_part = (value / *I256_DIVIDE_SCALE).as_i128();
    let low_part = (value % *I256_DIVIDE_SCALE).as_i128();
    let mut itoa_buf = itoa::Buffer::new();

    // Case 1: Integer-only formatting (no decimal places)
    if scale == 0 {
        if high_part > 0 {
            // Format high part first (most significant digits)
            f.write_str(itoa_buf.format(high_part))?;

            // Format low part with proper zero padding to maintain place value
            let low_str = itoa_buf.format(low_part);
            let zeros_count = I128_SCALE - low_str.len();
            if zeros_count > 0 {
                let zeros = LEADING_ZEROS[zeros_count];
                f.write_str(zeros)?;
            }
            f.write_str(low_str)
        } else {
            // Only low part has non-zero value
            f.write_str(itoa_buf.format(low_part))
        }
    }
    // Case 2: Decimal point falls within the high part (large scale)
    else if scale >= I128_SCALE {
        // Calculate how many decimal places are in the high part
        let high_scale = scale - I128_SCALE;
        let pow_scale = I128_POWERS_OF_10[high_scale];

        // Format the integer portion from the high part
        let int_part = high_part / pow_scale;
        f.write_str(itoa_buf.format(int_part))?;
        f.write_str(".")?;

        // Format the fractional portion from the high part
        if high_scale > 0 {
            let high_frac_part = high_part % pow_scale;
            let high_frac_str = itoa_buf.format(high_frac_part);

            // Add leading zeros if needed
            let high_zeros_count = high_scale - high_frac_str.len();
            if high_zeros_count > 0 {
                let zeros = LEADING_ZEROS[high_zeros_count];
                f.write_str(zeros)?;
            }
            f.write_str(high_frac_str)?;
        }

        // Format the low part with proper zero padding
        let mut low_buf = itoa::Buffer::new();
        let low_frac_str = low_buf.format(low_part);
        let low_zeros_count = I128_SCALE - low_frac_str.len();
        if low_zeros_count > 0 {
            let low_zeros = LEADING_ZEROS[low_zeros_count];
            f.write_str(low_zeros)?;
        }
        f.write_str(low_frac_str)
    }
    // Case 3: Decimal point falls within the low part
    else {
        // Format high part if it exists (integer portion)
        if high_part > 0 {
            f.write_str(itoa_buf.format(high_part))?;
        }
        let pow_scale = I128_POWERS_OF_10[scale];

        // Calculate integer part from low component
        let int_part = low_part / pow_scale;
        let int_str = itoa_buf.format(int_part);

        // If high part exists, we need to ensure proper place value with padding
        if high_part > 0 {
            let int_zeros_count = I128_SCALE - scale - int_str.len();
            if int_zeros_count > 0 {
                let int_zeros = LEADING_ZEROS[int_zeros_count];
                f.write_str(int_zeros)?;
            }
        }
        f.write_str(int_str)?;
        f.write_str(".")?;

        // Format fractional part from low component with proper zero padding
        let frac_part = low_part % pow_scale;
        let mut frac_buf = itoa::Buffer::new();
        let frac_str = frac_buf.format(frac_part);

        let frac_zeros_count = scale - frac_str.len();
        if frac_zeros_count > 0 {
            let frac_zeros = LEADING_ZEROS[frac_zeros_count];
            f.write_str(frac_zeros)?;
        }
        f.write_str(frac_str)
    }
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

    /// Every number orders by one exact value. Comparing through `f64` made
    /// integers and decimals past 53 bits of precision equal to the float
    /// they round to, which broke the order: `2^53 + 1` equaled the float
    /// `2^53`, which equals `2^53`, though `2^53 + 1 > 2^53`.
    #[test]
    fn test_number_comparison_is_exact() {
        use Ordering::*;
        let float = Number::Float64;
        let d64 = |value: i64, scale: u8| Number::Decimal64(Decimal64 { scale, value });
        let d128 = |value: i128, scale: u8| Number::Decimal128(Decimal128 { scale, value });
        let d256 = |value: i256, scale: u8| Number::Decimal256(Decimal256 { scale, value });
        // Each case is checked in both directions.
        let cases = [
            // Integers a float cannot represent.
            (
                Number::Int64(9_007_199_254_740_993),
                float(9_007_199_254_740_992.0),
                Greater,
            ),
            (
                Number::Int64(9_007_199_254_740_992),
                float(9_007_199_254_740_992.0),
                Equal,
            ),
            (
                Number::UInt64(u64::MAX),
                float(18_446_744_073_709_551_616.0),
                Less,
            ),
            (
                Number::UInt64(u64::MAX - 1023),
                float(u64::MAX as f64),
                Less,
            ),
            (Number::UInt64(1 << 53), float((1u64 << 53) as f64), Equal),
            // Decimals a float cannot represent.
            (
                d64(9_007_199_254_740_993, 0),
                float(9_007_199_254_740_992.0),
                Greater,
            ),
            // A float compares as its shortest decimal.
            (float(12.34), d64(1234, 2), Equal),
            (float(0.1), d64(1, 1), Equal),
            (float(12.34), d64(1235, 2), Less),
            (float(1e40), d256(i256::from(10u8).pow(40), 0), Equal),
            // Non-finite floats order as `OrderedFloat` orders them.
            (float(f64::NAN), Number::Int64(5), Greater),
            (float(f64::NAN), float(f64::NAN), Equal),
            (float(f64::INFINITY), Number::UInt64(u64::MAX), Greater),
            (float(f64::NEG_INFINITY), Number::Int64(i64::MIN), Less),
            (float(f64::NAN), d256(i256::MAX, 0), Greater),
            // Decimals of one type with scales too far apart to rescale, and
            // values too large to rescale without overflowing.
            (d256(i256::from(1), 77), d256(i256::from(1), 0), Less),
            (d256(i256::from(1), 200), d256(i256::from(1), 0), Less),
            (d256(i256::from(-1), 77), d256(i256::from(-1), 0), Greater),
            (d128(i128::MAX / 10 + 1, 0), d128(i128::MAX, 1), Greater),
            (d128(i128::MAX / 10 + 2, 0), d128(i128::MAX, 1), Greater),
            (d128(1, 39), d128(1, 0), Less),
            (d64(1, 39), d64(1, 0), Less),
            (d256(i256::MAX / 10 + 1, 0), d256(i256::MAX - 7, 1), Greater),
        ];
        for (l, r, order) in &cases {
            assert_eq!(l.cmp(r), *order, "{l:?} vs {r:?}");
            assert_eq!(r.cmp(l), order.reverse(), "{r:?} vs {l:?}");
        }

        // `as_f64` rounds the coefficient and then divides, so a decimal can
        // miss the exact value by more than the float it is compared with:
        // this one converts to `900719925474099.6`, though its exact value is
        // the float `900719925474099.5`.
        let decimal64 = d64(9_007_199_254_740_995, 1);
        let decimal128 = d128(90_071_992_547_409_950, 2);
        let near_float = float(900_719_925_474_099.5);
        assert_eq!(decimal64.cmp(&decimal128), Equal);
        assert_eq!(decimal128.cmp(&near_float), Equal);
        assert_eq!(decimal64.cmp(&near_float), Equal);
        assert_eq!(near_float.cmp(&decimal64), Equal);

        // The transitivity that the `f64` comparisons broke.
        let a = Number::Int64(9_007_199_254_740_993);
        let b = float(9_007_199_254_740_992.0);
        let c = Number::Int64(9_007_199_254_740_992);
        assert_eq!(a.cmp(&b), Greater);
        assert_eq!(b.cmp(&c), Equal);
        assert_eq!(a.cmp(&c), Greater);
        assert!(a > b && b == c && a > c);

        let mut sorted = [float(0.1), d64(1, 1), Number::Int64(3), float(2.5), a, b, c];
        sorted.sort();
        let texts: Vec<String> = sorted.iter().map(|n| n.to_string()).collect();
        // A float keeps its `.0` however it compared.
        assert_eq!(
            texts,
            [
                "0.1",
                "0.1",
                "2.5",
                "3",
                "9007199254740992.0",
                "9007199254740992",
                "9007199254740993"
            ]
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
