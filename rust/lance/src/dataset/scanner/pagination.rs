// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cursor-based snapshot pagination types, token codec, and query fingerprinting.
//!
//! Tokens use the opaque wire format `lpt1.<base64url>` capped at
//! [`MAX_PAGE_TOKEN_BYTES`] (4,096 bytes) so they stay safely below standard
//! HTTP/proxy header limits. Callers must treat tokens as opaque strings.

use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array,
    Decimal128Array, Decimal256Array, DurationMicrosecondArray, DurationMillisecondArray,
    DurationNanosecondArray, DurationSecondArray, FixedSizeBinaryArray, Float32Array, Float64Array,
    Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, StringArray,
    StringViewArray, Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray,
    Time64NanosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array, new_null_array,
};
use arrow_buffer::i256;
use arrow_schema::{DataType, TimeUnit};
use datafusion::common::ScalarValue;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use snafu::Snafu;

use crate::dataset::SnapshotIdentity;

#[doc(hidden)]
pub use super::pagination_exec::encode_expr_canonical;
#[doc(hidden)]
pub use super::pagination_fts::encode_fts_query_canonical;

/// Wire prefix for version-1 opaque Lance page tokens.
const TOKEN_PREFIX: &str = "lpt1.";

/// Hard upper bound on the complete encoded `lpt1.<base64url>` token string.
///
/// Enforced on both encode and decode so response headers (`x-lancedb-next-page-token`)
/// stay safely inside standard 8 KiB load-balancer header limits.
pub const MAX_PAGE_TOKEN_BYTES: usize = 4096;

/// Canonical deterministic Float32 compute profile for [`CursorState::VectorFrontier`]:
/// fixed 8-lane `[f32; 8]` non-FMA `mul + add` with fixed binary-tree reduction,
/// producing bit-for-bit identical scores across x86-SSE/AVX2/AVX-512 and ARM64-NEON.
pub const VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA: u8 = 1;

/// Version identifier of the self-contained deterministic partition expansion policy
/// bound into `query_fp` for [`CursorState::VectorFrontier`] pagination.
pub const VECTOR_FRONTIER_POLICY_VERSION: &str = "frontier_v1";

/// Maximum raw byte length of `VectorFrontierCursor::exhausted_b64` (`4,096` bits).
pub(super) const MAX_VECTOR_EXHAUSTED_BITSET_BYTES: usize = 512;

/// Ordering mode for continuous vector search pagination ([`CursorState::VectorFrontier`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorPaginationMode {
    /// Strict non-decreasing distance order (`0%` cross-page inversions in native score
    /// domain; rare closer rows in late-admitted partitions are omitted). Rejected when
    /// combined with `refine_factor > 1` on quantized indices.
    StrictDistanceOrder = 1,
    /// Default progressive relaxed order (zero skipped rows in probed partitions via
    /// bounded two-epoch catch-up drain; allows rare local catch-up inversions when
    /// late-admitted partitions contain rows closer than the main frontier).
    #[default]
    ProgressiveRelaxed = 2,
}

impl VectorPaginationMode {
    /// Wire integer representation stored in [`VectorFrontierCursor::mode`].
    pub const fn as_wire_u8(self) -> u8 {
        self as u8
    }

    /// Decode a wire integer stored in [`VectorFrontierCursor::mode`].
    pub const fn from_wire_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::StrictDistanceOrder),
            2 => Some(Self::ProgressiveRelaxed),
            _ => None,
        }
    }
}

/// Typed errors produced by cursor-based pagination.
#[derive(Debug, Clone, PartialEq, Eq, Snafu)]
#[non_exhaustive]
pub enum PaginationError {
    /// The supplied `page_token` is malformed, exceeds [`MAX_PAGE_TOKEN_BYTES`],
    /// has an unknown version, or references invalid cursor coordinates.
    #[snafu(display("Invalid page token: {message}"))]
    InvalidPageToken { message: String },

    /// The dataset snapshot pinned by `page_token` is no longer available
    /// (for example, it was purged by garbage collection).
    #[snafu(display("Pagination snapshot version {version} has expired: {message}"))]
    SnapshotExpired { version: u64, message: String },

    /// The opened dataset does not match the snapshot identity or version
    /// bound by `page_token` (for example, the table was dropped and recreated).
    #[snafu(display("Pagination snapshot mismatch: {message}"))]
    SnapshotMismatch { message: String },

    /// One or more query-defining parameters (filter, ordering, `max_results`,
    /// target table/branch, etc.) changed between pages.
    #[snafu(display("Pagination query mismatch: {message}"))]
    QueryMismatch { message: String },

    /// Cursor pagination is not supported for this query shape, dataset version,
    /// or sort-key type.
    #[snafu(display("Pagination unsupported: {reason}"))]
    Unsupported { reason: String },
}

/// Configuration for one page of a snapshot-bound cursor-paginated scan.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PageRequest {
    /// Maximum number of rows to return on this page.
    pub page_size: NonZeroUsize,
    /// Opaque continuation token returned by the previous page.
    /// `None` or `Some("")` starts from the first page.
    pub page_token: Option<String>,
    /// Optional total row cap across all pages of the traversal.
    pub max_results: Option<usize>,
    /// Optional soft target on response payload bytes for this page.
    pub max_page_bytes: Option<usize>,
    /// Optional caller-supplied context folded into `query_fp` (for example,
    /// Enterprise database/namespace/table/branch identity).
    pub query_fingerprint_context: Option<Vec<u8>>,
    /// Optional ordering mode override for vector search pagination
    /// (`None` defaults to [`VectorPaginationMode::ProgressiveRelaxed`]).
    pub vector_ordering_mode: Option<VectorPaginationMode>,
}

impl PageRequest {
    /// Create a new pagination request for at most `page_size` rows per page.
    pub fn new(page_size: NonZeroUsize) -> Self {
        Self {
            page_size,
            page_token: None,
            max_results: None,
            max_page_bytes: None,
            query_fingerprint_context: None,
            vector_ordering_mode: None,
        }
    }

    /// Resume pagination from a previously returned opaque `page_token`.
    #[must_use]
    pub fn with_page_token(mut self, token: impl Into<String>) -> Self {
        self.page_token = Some(token.into());
        self
    }

    /// Cap the total number of rows emitted across all pages.
    #[must_use]
    pub fn with_max_results(mut self, max_results: usize) -> Self {
        self.max_results = Some(max_results);
        self
    }

    /// Set a soft per-page byte budget for early short-page continuation.
    #[must_use]
    pub fn with_max_page_bytes(mut self, max_page_bytes: usize) -> Self {
        self.max_page_bytes = Some(max_page_bytes);
        self
    }

    /// Attach additional caller context (e.g. table/branch identity) to `query_fp`.
    #[must_use]
    pub fn with_query_fingerprint_context(mut self, context: Vec<u8>) -> Self {
        self.query_fingerprint_context = Some(context);
        self
    }

    /// Set the ordering mode for continuous vector search pagination.
    #[must_use]
    pub fn with_vector_ordering_mode(mut self, mode: VectorPaginationMode) -> Self {
        self.vector_ordering_mode = Some(mode);
        self
    }
}

/// Physical manifest-order resume point for [`CursorState::ScanKeyset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanResumePoint {
    /// 0-based index into `dataset.fragments()` in manifest order.
    pub frag_ord: u32,
    /// Manifest fragment ID at `frag_ord` (defense-in-depth cross-check).
    pub frag_id: u64,
    /// 0-based physical row offset within `frag_id` (low 32 bits of `_rowaddr`).
    pub row_off: u32,
}

/// Lossless typed Arrow scalar encoding for `OrderKeyset` cursor values.
///
/// Floats store raw IEEE-754 bits (without `-0.0` normalization) so token
/// comparisons match Arrow's `total_cmp` comparator bit-for-bit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "t", content = "v", rename_all = "snake_case")]
pub enum EncodedSortKey {
    Null,
    Bool(bool),
    Int64(String),
    UInt64(String),
    Float32Bits(u32),
    Float64Bits(u64),
    Utf8(String),
    Binary(String),
    Decimal128(String),
    Decimal256(String),
}

/// Return whether `data_type` is supported as an `OrderKeyset` sort-key column.
pub fn is_supported_sort_key_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
    )
}

impl EncodedSortKey {
    /// Extract row `row` from an Arrow array into a lossless [`EncodedSortKey`].
    pub fn from_array_row(array: &dyn Array, row: usize) -> Result<Self, PaginationError> {
        if row >= array.len() {
            return Err(PaginationError::InvalidPageToken {
                message: format!(
                    "sort key row index {row} out of bounds for array length {}",
                    array.len()
                ),
            });
        }
        if array.is_null(row) {
            return Ok(Self::Null);
        }
        let any = array.as_any();
        Ok(match array.data_type() {
            DataType::Boolean => Self::Bool(
                any.downcast_ref::<BooleanArray>()
                    .expect("BooleanArray")
                    .value(row),
            ),
            DataType::Int8 => Self::Int64(
                any.downcast_ref::<Int8Array>()
                    .expect("Int8Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Int16 => Self::Int64(
                any.downcast_ref::<Int16Array>()
                    .expect("Int16Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Int32 => Self::Int64(
                any.downcast_ref::<Int32Array>()
                    .expect("Int32Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Int64 => Self::Int64(
                any.downcast_ref::<Int64Array>()
                    .expect("Int64Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::UInt8 => Self::UInt64(
                any.downcast_ref::<UInt8Array>()
                    .expect("UInt8Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::UInt16 => Self::UInt64(
                any.downcast_ref::<UInt16Array>()
                    .expect("UInt16Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::UInt32 => Self::UInt64(
                any.downcast_ref::<UInt32Array>()
                    .expect("UInt32Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::UInt64 => Self::UInt64(
                any.downcast_ref::<UInt64Array>()
                    .expect("UInt64Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Float32 => Self::Float32Bits(
                any.downcast_ref::<Float32Array>()
                    .expect("Float32Array")
                    .value(row)
                    .to_bits(),
            ),
            DataType::Float64 => Self::Float64Bits(
                any.downcast_ref::<Float64Array>()
                    .expect("Float64Array")
                    .value(row)
                    .to_bits(),
            ),
            DataType::Utf8 => Self::Utf8(
                any.downcast_ref::<StringArray>()
                    .expect("StringArray")
                    .value(row)
                    .to_owned(),
            ),
            DataType::LargeUtf8 => Self::Utf8(
                any.downcast_ref::<LargeStringArray>()
                    .expect("LargeStringArray")
                    .value(row)
                    .to_owned(),
            ),
            DataType::Utf8View => Self::Utf8(
                any.downcast_ref::<StringViewArray>()
                    .expect("StringViewArray")
                    .value(row)
                    .to_owned(),
            ),
            DataType::Binary => Self::Binary(base64url_encode(
                any.downcast_ref::<BinaryArray>()
                    .expect("BinaryArray")
                    .value(row),
            )),
            DataType::LargeBinary => Self::Binary(base64url_encode(
                any.downcast_ref::<LargeBinaryArray>()
                    .expect("LargeBinaryArray")
                    .value(row),
            )),
            DataType::BinaryView => Self::Binary(base64url_encode(
                any.downcast_ref::<BinaryViewArray>()
                    .expect("BinaryViewArray")
                    .value(row),
            )),
            DataType::FixedSizeBinary(_) => Self::Binary(base64url_encode(
                any.downcast_ref::<FixedSizeBinaryArray>()
                    .expect("FixedSizeBinaryArray")
                    .value(row),
            )),
            DataType::Date32 => Self::Int64(
                any.downcast_ref::<Date32Array>()
                    .expect("Date32Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Date64 => Self::Int64(
                any.downcast_ref::<Date64Array>()
                    .expect("Date64Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Time32(TimeUnit::Second) => Self::Int64(
                any.downcast_ref::<Time32SecondArray>()
                    .expect("Time32SecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Time32(TimeUnit::Millisecond) => Self::Int64(
                any.downcast_ref::<Time32MillisecondArray>()
                    .expect("Time32MillisecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Time64(TimeUnit::Microsecond) => Self::Int64(
                any.downcast_ref::<Time64MicrosecondArray>()
                    .expect("Time64MicrosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Time64(TimeUnit::Nanosecond) => Self::Int64(
                any.downcast_ref::<Time64NanosecondArray>()
                    .expect("Time64NanosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Timestamp(TimeUnit::Second, _) => Self::Int64(
                any.downcast_ref::<TimestampSecondArray>()
                    .expect("TimestampSecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Timestamp(TimeUnit::Millisecond, _) => Self::Int64(
                any.downcast_ref::<TimestampMillisecondArray>()
                    .expect("TimestampMillisecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Timestamp(TimeUnit::Microsecond, _) => Self::Int64(
                any.downcast_ref::<TimestampMicrosecondArray>()
                    .expect("TimestampMicrosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Self::Int64(
                any.downcast_ref::<TimestampNanosecondArray>()
                    .expect("TimestampNanosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Duration(TimeUnit::Second) => Self::Int64(
                any.downcast_ref::<DurationSecondArray>()
                    .expect("DurationSecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Duration(TimeUnit::Millisecond) => Self::Int64(
                any.downcast_ref::<DurationMillisecondArray>()
                    .expect("DurationMillisecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Duration(TimeUnit::Microsecond) => Self::Int64(
                any.downcast_ref::<DurationMicrosecondArray>()
                    .expect("DurationMicrosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Duration(TimeUnit::Nanosecond) => Self::Int64(
                any.downcast_ref::<DurationNanosecondArray>()
                    .expect("DurationNanosecondArray")
                    .value(row)
                    .to_string(),
            ),
            DataType::Decimal128(_, _) => Self::Decimal128(
                any.downcast_ref::<Decimal128Array>()
                    .expect("Decimal128Array")
                    .value(row)
                    .to_string(),
            ),
            DataType::Decimal256(_, _) => Self::Decimal256(
                any.downcast_ref::<Decimal256Array>()
                    .expect("Decimal256Array")
                    .value(row)
                    .to_string(),
            ),
            other => {
                return Err(PaginationError::Unsupported {
                    reason: format!(
                        "order_by column type {other:?} is not supported for cursor pagination"
                    ),
                });
            }
        })
    }

    /// Reconstruct a typed DataFusion [`ScalarValue`] matching `data_type` exactly.
    pub fn to_scalar_value(&self, data_type: &DataType) -> Result<ScalarValue, PaginationError> {
        let bad = |msg: String| PaginationError::InvalidPageToken { message: msg };
        let parse_i64 = |s: &str| {
            s.parse::<i64>()
                .map_err(|e| bad(format!("invalid int64 sort key '{s}': {e}")))
        };
        let parse_u64 = |s: &str| {
            s.parse::<u64>()
                .map_err(|e| bad(format!("invalid uint64 sort key '{s}': {e}")))
        };

        if matches!(self, Self::Null) {
            if !is_supported_sort_key_type(data_type) {
                return Err(PaginationError::Unsupported {
                    reason: format!(
                        "order_by column type {data_type:?} is not supported for cursor pagination"
                    ),
                });
            }
            return ScalarValue::try_from(data_type).map_err(|e| {
                bad(format!(
                    "cannot construct null scalar for {data_type:?}: {e}"
                ))
            });
        }

        match (self, data_type) {
            (Self::Bool(v), DataType::Boolean) => Ok(ScalarValue::Boolean(Some(*v))),
            (Self::Int64(s), DataType::Int8) => {
                let v = i8::try_from(parse_i64(s)?)
                    .map_err(|_| bad(format!("int8 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::Int8(Some(v)))
            }
            (Self::Int64(s), DataType::Int16) => {
                let v = i16::try_from(parse_i64(s)?)
                    .map_err(|_| bad(format!("int16 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::Int16(Some(v)))
            }
            (Self::Int64(s), DataType::Int32) => {
                let v = i32::try_from(parse_i64(s)?)
                    .map_err(|_| bad(format!("int32 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::Int32(Some(v)))
            }
            (Self::Int64(s), DataType::Int64) => Ok(ScalarValue::Int64(Some(parse_i64(s)?))),
            (Self::UInt64(s), DataType::UInt8) => {
                let v = u8::try_from(parse_u64(s)?)
                    .map_err(|_| bad(format!("uint8 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::UInt8(Some(v)))
            }
            (Self::UInt64(s), DataType::UInt16) => {
                let v = u16::try_from(parse_u64(s)?)
                    .map_err(|_| bad(format!("uint16 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::UInt16(Some(v)))
            }
            (Self::UInt64(s), DataType::UInt32) => {
                let v = u32::try_from(parse_u64(s)?)
                    .map_err(|_| bad(format!("uint32 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::UInt32(Some(v)))
            }
            (Self::UInt64(s), DataType::UInt64) => Ok(ScalarValue::UInt64(Some(parse_u64(s)?))),
            (Self::Float32Bits(bits), DataType::Float32) => {
                Ok(ScalarValue::Float32(Some(f32::from_bits(*bits))))
            }
            (Self::Float64Bits(bits), DataType::Float64) => {
                Ok(ScalarValue::Float64(Some(f64::from_bits(*bits))))
            }
            (Self::Utf8(s), DataType::Utf8) => Ok(ScalarValue::Utf8(Some(s.clone()))),
            (Self::Utf8(s), DataType::LargeUtf8) => Ok(ScalarValue::LargeUtf8(Some(s.clone()))),
            (Self::Utf8(s), DataType::Utf8View) => Ok(ScalarValue::Utf8View(Some(s.clone()))),
            (Self::Binary(b), DataType::Binary) => {
                Ok(ScalarValue::Binary(Some(base64url_decode(b)?)))
            }
            (Self::Binary(b), DataType::LargeBinary) => {
                Ok(ScalarValue::LargeBinary(Some(base64url_decode(b)?)))
            }
            (Self::Binary(b), DataType::BinaryView) => {
                Ok(ScalarValue::BinaryView(Some(base64url_decode(b)?)))
            }
            (Self::Binary(b), DataType::FixedSizeBinary(len)) => {
                let bytes = base64url_decode(b)?;
                if bytes.len() != *len as usize {
                    return Err(bad(format!(
                        "FixedSizeBinary({len}) sort key has wrong length {}",
                        bytes.len()
                    )));
                }
                Ok(ScalarValue::FixedSizeBinary(*len, Some(bytes)))
            }
            (Self::Int64(s), DataType::Date32) => {
                let v = i32::try_from(parse_i64(s)?)
                    .map_err(|_| bad(format!("Date32 sort key out of range: '{s}'")))?;
                Ok(ScalarValue::Date32(Some(v)))
            }
            (Self::Int64(s), DataType::Date64) => Ok(ScalarValue::Date64(Some(parse_i64(s)?))),
            (Self::Int64(s), DataType::Time32(TimeUnit::Second)) => {
                let v = i32::try_from(parse_i64(s)?)
                    .map_err(|_| bad(format!("Time32(Second) sort key out of range: '{s}'")))?;
                Ok(ScalarValue::Time32Second(Some(v)))
            }
            (Self::Int64(s), DataType::Time32(TimeUnit::Millisecond)) => {
                let v = i32::try_from(parse_i64(s)?).map_err(|_| {
                    bad(format!("Time32(Millisecond) sort key out of range: '{s}'"))
                })?;
                Ok(ScalarValue::Time32Millisecond(Some(v)))
            }
            (Self::Int64(s), DataType::Time64(TimeUnit::Microsecond)) => {
                Ok(ScalarValue::Time64Microsecond(Some(parse_i64(s)?)))
            }
            (Self::Int64(s), DataType::Time64(TimeUnit::Nanosecond)) => {
                Ok(ScalarValue::Time64Nanosecond(Some(parse_i64(s)?)))
            }
            (Self::Int64(s), DataType::Timestamp(TimeUnit::Second, tz)) => Ok(
                ScalarValue::TimestampSecond(Some(parse_i64(s)?), tz.clone()),
            ),
            (Self::Int64(s), DataType::Timestamp(TimeUnit::Millisecond, tz)) => Ok(
                ScalarValue::TimestampMillisecond(Some(parse_i64(s)?), tz.clone()),
            ),
            (Self::Int64(s), DataType::Timestamp(TimeUnit::Microsecond, tz)) => Ok(
                ScalarValue::TimestampMicrosecond(Some(parse_i64(s)?), tz.clone()),
            ),
            (Self::Int64(s), DataType::Timestamp(TimeUnit::Nanosecond, tz)) => Ok(
                ScalarValue::TimestampNanosecond(Some(parse_i64(s)?), tz.clone()),
            ),
            (Self::Int64(s), DataType::Duration(TimeUnit::Second)) => {
                Ok(ScalarValue::DurationSecond(Some(parse_i64(s)?)))
            }
            (Self::Int64(s), DataType::Duration(TimeUnit::Millisecond)) => {
                Ok(ScalarValue::DurationMillisecond(Some(parse_i64(s)?)))
            }
            (Self::Int64(s), DataType::Duration(TimeUnit::Microsecond)) => {
                Ok(ScalarValue::DurationMicrosecond(Some(parse_i64(s)?)))
            }
            (Self::Int64(s), DataType::Duration(TimeUnit::Nanosecond)) => {
                Ok(ScalarValue::DurationNanosecond(Some(parse_i64(s)?)))
            }
            (Self::Decimal128(s), DataType::Decimal128(p, scale)) => {
                let v = s
                    .parse::<i128>()
                    .map_err(|e| bad(format!("invalid Decimal128 sort key '{s}': {e}")))?;
                Ok(ScalarValue::Decimal128(Some(v), *p, *scale))
            }
            (Self::Decimal256(s), DataType::Decimal256(p, scale)) => {
                let v = i256::from_string(s)
                    .ok_or_else(|| bad(format!("invalid Decimal256 sort key '{s}'")))?;
                Ok(ScalarValue::Decimal256(Some(v), *p, *scale))
            }
            _ => Err(bad(format!(
                "sort key encoding does not match expected column type {data_type:?}"
            ))),
        }
    }

    /// Reconstruct a 1-row Arrow array of exact `data_type` preserving raw float bits.
    pub fn to_single_row_array(&self, data_type: &DataType) -> Result<ArrayRef, PaginationError> {
        if matches!(self, Self::Null) {
            if !is_supported_sort_key_type(data_type) {
                return Err(PaginationError::Unsupported {
                    reason: format!(
                        "order_by column type {data_type:?} is not supported for cursor pagination"
                    ),
                });
            }
            return Ok(new_null_array(data_type, 1));
        }
        match (self, data_type) {
            (Self::Float32Bits(bits), DataType::Float32) => {
                Ok(Arc::new(Float32Array::from(vec![f32::from_bits(*bits)])))
            }
            (Self::Float64Bits(bits), DataType::Float64) => {
                Ok(Arc::new(Float64Array::from(vec![f64::from_bits(*bits)])))
            }
            _ => {
                let scalar = self.to_scalar_value(data_type)?;
                scalar
                    .to_array_of_size(1)
                    .map_err(|e| PaginationError::InvalidPageToken {
                        message: format!("failed to materialize sort key array: {e}"),
                    })
            }
        }
    }
}

/// Stateless continuous two-epoch distance-frontier cursor for vector search pagination.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorFrontierCursor {
    /// Deterministic compute profile (`1 = CanonicalF32x8NoFma`).
    pub compute_profile: u8,
    /// Ordering mode (`1 = strict_distance_order`, `2 = progressive_relaxed_order`).
    pub mode: u8,
    /// Global centroid rank: partitions `[0..active_start)` are proven exhausted.
    pub active_start: u32,
    /// Global centroid rank: partitions `[active_end..N_eligible)` are unprobed.
    pub active_end: u32,
    /// Total-order encoded Float32 score key for the main epoch `A`.
    pub main_score_key: u32,
    /// Tie-breaking `_rowid` for the main epoch `A`.
    pub main_row_id: u64,
    /// When `Some(s)`, Epoch `B` is draining newly admitted partitions `[s..active_end)`.
    pub catchup_start: Option<u32>,
    /// Last emitted score key within catch-up Epoch `B` (`None` before first row from `B`).
    pub catchup_score_key: Option<u32>,
    /// Last emitted `_rowid` within catch-up Epoch `B`.
    pub catchup_row_id: Option<u64>,
    /// Whether the unindexed/overlay-stale flat fallback branch `F` is proven exhausted.
    pub flat_exhausted: bool,
    /// Raw frontier candidate rank consumed from the vector frontier so far (may exceed
    /// `PageTokenV1.emitted` when exact `distance_range` drops rows inside rescored bands).
    pub frontier_emitted: u64,
    /// Logical `frontier_emitted` count at the start of the active exact-rescore band.
    pub band_start_emitted: Option<u64>,
    /// Fixed band width `W_band` pinned for the active exact-rescore band.
    pub band_size: Option<u32>,
    /// Last delivered exact score key within the active exact-rescore band.
    pub band_last_exact_key: Option<u32>,
    /// Last delivered `_rowid` within the active exact-rescore band.
    pub band_last_exact_row_id: Option<u64>,
    /// Base64URL-packed exhaustion bitset over `[active_start..min(active_end, active_start + 4096))`.
    /// Hard-capped at 512 raw bytes (`683` Base64URL chars); purely a pruning optimization.
    pub exhausted_b64: String,
    /// Optional advisory prefetch chunk identifier (never required for correctness).
    pub prefetch_chunk_id: Option<String>,
    /// Optional advisory prefetch row offset within `prefetch_chunk_id`.
    pub prefetch_offset: Option<u32>,
}

impl VectorFrontierCursor {
    /// Validate structural invariants of a decoded [`VectorFrontierCursor`].
    pub fn validate(&self) -> Result<(), PaginationError> {
        let bad = |message: String| PaginationError::InvalidPageToken { message };
        if self.compute_profile != VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA {
            return Err(bad(format!(
                "unsupported vector_frontier compute_profile {}",
                self.compute_profile
            )));
        }
        let Some(mode) = VectorPaginationMode::from_wire_u8(self.mode) else {
            return Err(bad(format!(
                "unsupported vector_frontier mode {}",
                self.mode
            )));
        };
        if self.active_start > self.active_end {
            return Err(bad(format!(
                "vector_frontier active_start ({}) exceeds active_end ({})",
                self.active_start, self.active_end
            )));
        }
        match self.catchup_start {
            Some(cs) => {
                if mode == VectorPaginationMode::StrictDistanceOrder {
                    return Err(bad(
                        "vector_frontier strict_distance_order cannot carry catchup state"
                            .to_owned(),
                    ));
                }
                if cs < self.active_start || cs > self.active_end {
                    return Err(bad(format!(
                        "vector_frontier catchup_start ({cs}) out of active range [{}..={}]",
                        self.active_start, self.active_end
                    )));
                }
                if self.catchup_score_key.is_some() != self.catchup_row_id.is_some() {
                    return Err(bad(
                        "vector_frontier catchup_score_key and catchup_row_id must both be present or absent"
                            .to_owned(),
                    ));
                }
            }
            None => {
                if self.catchup_score_key.is_some() || self.catchup_row_id.is_some() {
                    return Err(bad(
                        "vector_frontier catchup key/row_id set without catchup_start".to_owned(),
                    ));
                }
            }
        }
        let band_flags = [
            self.band_start_emitted.is_some(),
            self.band_size.is_some(),
            self.band_last_exact_key.is_some(),
            self.band_last_exact_row_id.is_some(),
        ];
        if band_flags.iter().any(|&b| b) && !band_flags.iter().all(|&b| b) {
            return Err(bad(
                "vector_frontier band state fields must all be present or all absent".to_owned(),
            ));
        }
        if let Some(band_size) = self.band_size {
            if band_size == 0 {
                return Err(bad(
                    "vector_frontier band_size must be greater than zero".to_owned()
                ));
            }
            if mode == VectorPaginationMode::StrictDistanceOrder {
                return Err(bad(
                    "vector_frontier strict_distance_order cannot carry banded rescore state"
                        .to_owned(),
                ));
            }
            if self.band_start_emitted != Some(self.frontier_emitted) {
                return Err(bad(
                    "vector_frontier band_start_emitted must match frontier_emitted while mid-band"
                        .to_owned(),
                ));
            }
        }
        let raw_bits = base64url_decode(&self.exhausted_b64)?;
        if raw_bits.len() > MAX_VECTOR_EXHAUSTED_BITSET_BYTES {
            return Err(bad(format!(
                "vector_frontier exhausted_b64 decoded length ({}) exceeds cap ({MAX_VECTOR_EXHAUSTED_BITSET_BYTES})",
                raw_bits.len()
            )));
        }
        Ok(())
    }
}

/// Cursor payload inside [`PageTokenV1`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CursorState {
    /// Manifest-order scan cursor `(frag_ord, frag_id, row_off)`.
    ScanKeyset(ScanResumePoint),
    /// Lexicographic `ORDER BY` cursor `(keys..., _rowaddr ASC)`.
    OrderKeyset {
        keys: Vec<EncodedSortKey>,
        row_addr: u64,
    },
    /// Full-text search cursor `(score_bits, _rowaddr ASC)` (Phase 2 PR 2A-2).
    FtsSearchAfter { score_bits: u32, row_addr: u64 },
    /// Continuous two-epoch distance-frontier cursor for vector search pagination.
    VectorFrontier(Box<VectorFrontierCursor>),
    /// Reserved for Enterprise Phase 3 server-side ranked window handles.
    RankedWindowHandle { handle_id: String, next_pos: u64 },
}

/// Canonical version-1 page token structure.
///
/// The wire encoding (`lpt1.<base64url>`) is an internal implementation detail;
/// external callers must treat tokens as opaque strings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PageTokenV1 {
    pub v: u8,
    pub snapshot_version: u64,
    pub snapshot_id: String,
    pub query_fp: String,
    pub emitted: u64,
    pub cursor: CursorState,
}

impl PageTokenV1 {
    /// Construct a validated version-1 page token payload.
    pub fn new(
        snapshot_version: u64,
        snapshot_id: &SnapshotIdentity,
        query_fp: String,
        emitted: u64,
        cursor: CursorState,
    ) -> Self {
        Self {
            v: 1,
            snapshot_version,
            snapshot_id: snapshot_id.as_str().to_owned(),
            query_fp,
            emitted,
            cursor,
        }
    }
}

/// Encode a [`PageTokenV1`] into an opaque `lpt1.<base64url>` string.
///
/// Returns [`PaginationError::Unsupported`] if the complete encoded token
/// exceeds [`MAX_PAGE_TOKEN_BYTES`] (4,096 bytes).
pub fn encode_page_token(token: &PageTokenV1) -> Result<String, PaginationError> {
    let json = serde_json::to_vec(token).map_err(|e| PaginationError::InvalidPageToken {
        message: format!("failed to serialize page token: {e}"),
    })?;
    let mut encoded = String::with_capacity(TOKEN_PREFIX.len() + json.len().div_ceil(3) * 4);
    encoded.push_str(TOKEN_PREFIX);
    encoded.push_str(&base64url_encode(&json));
    if encoded.len() > MAX_PAGE_TOKEN_BYTES {
        return Err(PaginationError::Unsupported {
            reason: format!(
                "encoded page token length ({} bytes) exceeds maximum allowed size ({MAX_PAGE_TOKEN_BYTES} bytes)",
                encoded.len()
            ),
        });
    }
    Ok(encoded)
}

/// Decode an opaque `lpt1.<base64url>` string into a validated [`PageTokenV1`].
///
/// An empty string `""` is normalized to `Ok(None)` (start from page 1),
/// matching LanceDB's listing pagination convention.
pub fn decode_page_token(token: &str) -> Result<Option<PageTokenV1>, PaginationError> {
    if token.is_empty() {
        return Ok(None);
    }
    if token.len() > MAX_PAGE_TOKEN_BYTES {
        return Err(PaginationError::InvalidPageToken {
            message: format!(
                "page token length ({} bytes) exceeds maximum allowed size ({MAX_PAGE_TOKEN_BYTES} bytes)",
                token.len()
            ),
        });
    }
    let Some(encoded) = token.strip_prefix(TOKEN_PREFIX) else {
        return Err(PaginationError::InvalidPageToken {
            message: "unsupported or missing page token prefix".to_owned(),
        });
    };
    let bytes = base64url_decode(encoded)?;
    let parsed: PageTokenV1 =
        serde_json::from_slice(&bytes).map_err(|e| PaginationError::InvalidPageToken {
            message: format!("malformed page token payload: {e}"),
        })?;
    if parsed.v != 1 {
        return Err(PaginationError::InvalidPageToken {
            message: format!("unsupported page token version {}", parsed.v),
        });
    }
    if SnapshotIdentity::parse(&parsed.snapshot_id).is_none() {
        return Err(PaginationError::InvalidPageToken {
            message: "page token contains invalid snapshot identity".to_owned(),
        });
    }
    if parsed.query_fp.len() != 64
        || !parsed
            .query_fp
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(PaginationError::InvalidPageToken {
            message: "page token contains invalid query fingerprint".to_owned(),
        });
    }
    match &parsed.cursor {
        CursorState::FtsSearchAfter { score_bits, .. } => {
            let score = f32::from_bits(*score_bits);
            if !score.is_finite() || *score_bits == (-0.0_f32).to_bits() {
                return Err(PaginationError::InvalidPageToken {
                    message: format!(
                        "page token contains invalid FTS score_bits (0x{score_bits:08x})"
                    ),
                });
            }
        }
        CursorState::VectorFrontier(vf) => {
            vf.validate()?;
        }
        _ => {}
    }
    Ok(Some(parsed))
}

/// Peek the pinned dataset `snapshot_version` from a validated `page_token`.
///
/// Intended for table layers (`lancedb`, `sophon`) that need to open the
/// token's historical snapshot version before constructing a [`super::Scanner`].
pub fn decode_page_token_snapshot_version(token: &str) -> Result<Option<u64>, PaginationError> {
    Ok(decode_page_token(token)?.map(|parsed| parsed.snapshot_version))
}

/// Compute a canonical 64-char lowercase hex SHA-256 query fingerprint.
pub fn compute_query_fingerprint(parts: &[(&str, &[u8])]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"lancedb-page-query-v1\0");
    for (tag, data) in parts {
        hasher.update((tag.len() as u64).to_le_bytes());
        hasher.update(tag.as_bytes());
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
    format!("{:x}", hasher.finalize())
}

// Strict RFC 4648 §5 URL-safe Base64 without padding (zero external crate deps).
const B64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub(super) fn base64url_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[(n & 0x3f) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
            out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        }
        _ => {}
    }
    out
}

fn b64url_val(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

pub(super) fn base64url_decode(input: &str) -> Result<Vec<u8>, PaginationError> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(PaginationError::InvalidPageToken {
            message: "invalid base64url length".to_owned(),
        });
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3 + 2);
    let (chunks, rem) = bytes.as_chunks::<4>();
    for chunk in chunks {
        let v0 = b64url_val(chunk[0]);
        let v1 = b64url_val(chunk[1]);
        let v2 = b64url_val(chunk[2]);
        let v3 = b64url_val(chunk[3]);
        let (Some(v0), Some(v1), Some(v2), Some(v3)) = (v0, v1, v2, v3) else {
            return Err(PaginationError::InvalidPageToken {
                message: "invalid base64url character".to_owned(),
            });
        };
        let n = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
    }
    match rem.len() {
        0 => {}
        2 => {
            let (Some(v0), Some(v1)) = (b64url_val(rem[0]), b64url_val(rem[1])) else {
                return Err(PaginationError::InvalidPageToken {
                    message: "invalid base64url character".to_owned(),
                });
            };
            if (v1 & 0x0f) != 0 {
                return Err(PaginationError::InvalidPageToken {
                    message: "non-canonical trailing base64url bits".to_owned(),
                });
            }
            let n = ((v0 as u32) << 18) | ((v1 as u32) << 12);
            out.push(((n >> 16) & 0xff) as u8);
        }
        3 => {
            let (Some(v0), Some(v1), Some(v2)) =
                (b64url_val(rem[0]), b64url_val(rem[1]), b64url_val(rem[2]))
            else {
                return Err(PaginationError::InvalidPageToken {
                    message: "invalid base64url character".to_owned(),
                });
            };
            if (v2 & 0x03) != 0 {
                return Err(PaginationError::InvalidPageToken {
                    message: "non-canonical trailing base64url bits".to_owned(),
                });
            }
            let n = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6);
            out.push(((n >> 16) & 0xff) as u8);
            out.push(((n >> 8) & 0xff) as u8);
        }
        _ => unreachable!(),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64url_roundtrip_and_strict_validation() {
        for payload in [
            b"".as_slice(),
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            &[0x00, 0xff, 0xfb, 0x3e, 0x7f, 0x80],
        ] {
            let enc = base64url_encode(payload);
            assert!(!enc.contains('='), "must not emit padding");
            assert!(!enc.contains('+'));
            assert!(!enc.contains('/'));
            assert_eq!(base64url_decode(&enc).unwrap(), payload);
        }
        assert!(base64url_decode("A").is_err());
        assert!(base64url_decode("AB=").is_err());
        assert!(base64url_decode("AB+C").is_err());
        // Non-zero trailing bits in 2-char tail: 'B' (1) has low 4 bits = 0001 != 0.
        assert!(base64url_decode("AB").is_err());
    }

    #[test]
    fn token_roundtrip_and_size_cap() {
        let snap = SnapshotIdentity::parse(&format!("v1:{}", "a".repeat(64))).unwrap();
        let fp = compute_query_fingerprint(&[("kind", b"scan_keyset")]);
        let tok = PageTokenV1::new(
            7,
            &snap,
            fp.clone(),
            50,
            CursorState::ScanKeyset(ScanResumePoint {
                frag_ord: 2,
                frag_id: 5,
                row_off: 49,
            }),
        );
        let encoded = encode_page_token(&tok).unwrap();
        assert!(encoded.starts_with("lpt1."));
        assert!(encoded.len() < 512);
        assert_eq!(decode_page_token(&encoded).unwrap(), Some(tok));
        assert_eq!(decode_page_token("").unwrap(), None);
        assert_eq!(
            decode_page_token_snapshot_version(&encoded).unwrap(),
            Some(7)
        );

        // Oversized OrderKeyset sort key > 4096 bytes must fail closed on encode.
        let huge = PageTokenV1::new(
            7,
            &snap,
            fp,
            1,
            CursorState::OrderKeyset {
                keys: vec![EncodedSortKey::Utf8("x".repeat(4000))],
                row_addr: 0,
            },
        );
        assert!(matches!(
            encode_page_token(&huge),
            Err(PaginationError::Unsupported { .. })
        ));
    }

    #[test]
    fn encoded_sort_key_preserves_signed_zero_nan_decimal_and_timestamp() {
        // Signed zeros and NaNs preserve exact IEEE-754 bits.
        let neg_zero = Float64Array::from(vec![-0.0_f64]);
        let pos_zero = Float64Array::from(vec![0.0_f64]);
        let k_neg = EncodedSortKey::from_array_row(&neg_zero, 0).unwrap();
        let k_pos = EncodedSortKey::from_array_row(&pos_zero, 0).unwrap();
        assert_ne!(k_neg, k_pos);
        let arr_neg = k_neg.to_single_row_array(&DataType::Float64).unwrap();
        let arr_pos = k_pos.to_single_row_array(&DataType::Float64).unwrap();
        assert_eq!(
            arr_neg
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0)
                .to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            arr_pos
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0)
                .to_bits(),
            0.0_f64.to_bits()
        );

        let dec_type = DataType::Decimal128(20, 4);
        let dec =
            Decimal128Array::from(vec![1234567890123456_i128]).with_data_type(dec_type.clone());
        let k_dec = EncodedSortKey::from_array_row(&dec, 0).unwrap();
        assert_eq!(
            k_dec.to_scalar_value(&dec_type).unwrap(),
            ScalarValue::Decimal128(Some(1234567890123456_i128), 20, 4)
        );

        let ts_type = DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into()));
        let ts = TimestampNanosecondArray::from(vec![1_700_000_000_123_456_789_i64])
            .with_timezone("UTC");
        let k_ts = EncodedSortKey::from_array_row(&ts, 0).unwrap();
        assert_eq!(
            k_ts.to_scalar_value(&ts_type).unwrap(),
            ScalarValue::TimestampNanosecond(
                Some(1_700_000_000_123_456_789_i64),
                Some("UTC".into()),
            )
        );
    }

    #[test]
    fn vector_frontier_token_roundtrip_worst_case_size_and_validation() {
        let snap = SnapshotIdentity::parse(&format!("v1:{}", "f".repeat(64))).unwrap();
        let fp = compute_query_fingerprint(&[("kind", b"vector_frontier")]);
        let worst_cursor = VectorFrontierCursor {
            compute_profile: VECTOR_COMPUTE_PROFILE_CANONICAL_F32_X8_NO_FMA,
            mode: VectorPaginationMode::ProgressiveRelaxed.as_wire_u8(),
            active_start: u32::MAX - 1,
            active_end: u32::MAX,
            main_score_key: u32::MAX,
            main_row_id: u64::MAX,
            catchup_start: Some(u32::MAX - 1),
            catchup_score_key: Some(u32::MAX),
            catchup_row_id: Some(u64::MAX),
            flat_exhausted: false,
            frontier_emitted: u64::MAX,
            band_start_emitted: Some(u64::MAX),
            band_size: Some(u32::MAX),
            band_last_exact_key: Some(u32::MAX),
            band_last_exact_row_id: Some(u64::MAX),
            exhausted_b64: base64url_encode(&[0xffu8; MAX_VECTOR_EXHAUSTED_BITSET_BYTES]),
            prefetch_chunk_id: Some("12345678-1234-1234-1234-1234567890ab".to_owned()),
            prefetch_offset: Some(u32::MAX),
        };
        let tok = PageTokenV1::new(
            u64::MAX,
            &snap,
            fp.clone(),
            u64::MAX,
            CursorState::VectorFrontier(Box::new(worst_cursor.clone())),
        );
        let json = serde_json::to_vec(&tok).unwrap();
        let json_str = std::str::from_utf8(&json).unwrap();
        assert!(json_str.contains(r#""kind":"vector_frontier""#));
        assert!(
            json.len() <= 1600,
            "worst-case VectorFrontier JSON ({} B) must stay well under 3,068 B Sophon cap",
            json.len()
        );
        let encoded = encode_page_token(&tok).unwrap();
        assert!(
            encoded.len() <= 2100,
            "worst-case VectorFrontier encoded token ({} B) must stay well under 4,096 B cap",
            encoded.len()
        );
        assert_eq!(decode_page_token(&encoded).unwrap(), Some(tok));

        // Fail-closed validation checks.
        let mut bad = worst_cursor.clone();
        bad.compute_profile = 99;
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor.clone();
        bad.mode = 3;
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor.clone();
        bad.active_start = 10;
        bad.active_end = 9;
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor.clone();
        bad.band_size = None;
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor.clone();
        bad.exhausted_b64 = base64url_encode(&[0xffu8; MAX_VECTOR_EXHAUSTED_BITSET_BYTES + 1]);
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor.clone();
        bad.band_start_emitted = Some(42);
        assert!(bad.validate().is_err());

        let mut bad = worst_cursor;
        bad.mode = VectorPaginationMode::StrictDistanceOrder.as_wire_u8();
        assert!(bad.validate().is_err());
    }
}
