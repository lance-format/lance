// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Configuration for compression parameters
//!
//! This module provides types for configuring compression strategies
//! on a per-column or per-type basis using a parameter-driven approach.

use std::collections::HashMap;

use arrow_schema::DataType;
use lance_arrow::DataTypeExt;
use lance_core::{Error, Result, datatypes::Field};

use crate::constants::MINICHUNK_SIZE_META_KEY;

/// Byte stream split encoding mode
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BssMode {
    /// Never use BSS
    Off,
    /// Always use BSS for floating point data
    On,
    /// Automatically decide based on data characteristics
    Auto,
}

impl BssMode {
    /// Convert to internal sensitivity value
    pub fn to_sensitivity(&self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::On => 1.0,
            Self::Auto => 0.5, // Default sensitivity for auto mode
        }
    }

    /// Parse from string
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "off" => Some(Self::Off),
            "on" => Some(Self::On),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// ALP (Adaptive Lossless floating-Point) encoding mode
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlpMode {
    /// Never use ALP
    Off,
    /// Always use ALP for floating point data
    On,
    /// Automatically use ALP when it is beneficial
    Auto,
}

impl AlpMode {
    /// Parse from string
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "off" => Some(Self::Off),
            "on" => Some(Self::On),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// Lossless integer prediction along one logical axis inside each tensor.
///
/// The axis excludes the dataset row dimension. For an HWC tensor, axis 1
/// predicts each channel from the preceding pixel in the same scanline.
///
/// ```
/// use lance_encoding::compression_config::{AxisDeltaMode, CompressionFieldParams};
/// let params = CompressionFieldParams {
///     compression: Some("zstd".into()),
///     axis_delta: Some(AxisDeltaMode::Auto { axis: Some(1) }),
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisDeltaMode {
    /// Keep the existing tensor encoding without prediction.
    Off,
    /// Sample complete tensors to choose raw, direct compression, or prediction plus compression.
    /// Keep raw encoding when neither compressed candidate saves enough space.
    /// `None` tries the longest physical dimension, choosing the innermost on ties.
    /// `Some(axis)` selects a zero-based logical axis instead.
    Auto { axis: Option<usize> },
    /// Require prediction in per-value pages, rejecting unsupported types and layouts.
    On { axis: usize },
}

/// Compression parameter configuration
#[derive(Debug, Clone, PartialEq)]
pub struct CompressionParams {
    /// Column-level parameters: column name/pattern -> parameters
    pub columns: HashMap<String, CompressionFieldParams>,

    /// Type-level parameters: data type name -> parameters
    pub types: HashMap<String, CompressionFieldParams>,
}

/// Field-level compression parameters
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompressionFieldParams {
    /// RLE threshold (0.0-1.0)
    /// When run_count < num_values * threshold, RLE will be used
    pub rle_threshold: Option<f64>,

    /// General compression scheme: "lz4", "zstd", "none"
    pub compression: Option<String>,

    /// Compression level (only for schemes that support it, e.g., zstd)
    pub compression_level: Option<i32>,

    /// Byte stream split mode for floating point data
    pub bss: Option<BssMode>,

    /// ALP mode for floating point data
    pub alp: Option<AlpMode>,

    /// Integer tensor prediction for unstable 2.3 per-value pages. Unset uses
    /// `AxisDeltaMode::Auto { axis: None }`; `Some(AxisDeltaMode::Off)` disables it.
    /// General compression and its level are configured independently.
    pub axis_delta: Option<AxisDeltaMode>,

    /// Target uncompressed bytes per mini-block chunk. Unset uses the codec default.
    /// Fixed-width mini-blocks support this target in Lance 2.2 and later.
    pub minichunk_size: Option<i64>,
}

impl CompressionParams {
    /// Create empty compression parameters
    pub fn new() -> Self {
        Self {
            columns: HashMap::new(),
            types: HashMap::new(),
        }
    }

    /// Apply the type defaults and then one matching column rule.
    ///
    /// An exact name wins. Among patterns with a single `*`, the one with the
    /// most literal characters wins, with ties going to the lexicographically
    /// greatest pattern.
    pub fn get_field_params(
        &self,
        field_name: &str,
        data_type: &DataType,
    ) -> CompressionFieldParams {
        let mut params = CompressionFieldParams::default();

        // Apply type-level parameters
        let type_name = data_type.to_string();
        if let Some(type_params) = self.types.get(&type_name) {
            params.merge(type_params);
        }

        let column_params = self.columns.get(field_name).or_else(|| {
            self.columns
                .iter()
                .filter(|(pattern, _)| matches_pattern(field_name, pattern))
                .max_by_key(|(pattern, _)| (pattern.chars().count(), pattern.as_str()))
                .map(|(_, params)| params)
        });
        if let Some(col_params) = column_params {
            params.merge(col_params);
        }

        params
    }

    /// Validate the effective mini-block byte target, with field metadata taking
    /// precedence over programmatic column and type settings. Binary-like fields
    /// keep their historical metadata parsing. `max_binary_metadata_size` sets
    /// the largest binary metadata hint accepted by the selected file version.
    /// A nonpositive legacy hint is handled by the binary encoder and returns `None`.
    pub fn minichunk_size(
        &self,
        field: &Field,
        max_binary_metadata_size: Option<i64>,
    ) -> Result<Option<u64>> {
        let metadata = minichunk_size_from_metadata(field);
        if matches!(&metadata, Ok(None)) && self.columns.is_empty() && self.types.is_empty() {
            return Ok(None);
        }
        let data_type = field.data_type();
        let metadata_size = if data_type.is_binary_like() {
            let metadata_size = metadata
                .ok()
                .flatten()
                .filter(|&size| max_binary_metadata_size.is_none_or(|max| size <= max));
            if let Some(size) = metadata_size {
                // The binary codec accepts signed metadata hints. In particular,
                // a nonpositive hint still selects its minimum chunk cardinality.
                return Ok(u64::try_from(size).ok().filter(|&size| size > 0));
            }
            None
        } else if data_type.is_fixed_stride() || matches!(data_type, DataType::Interval(_)) {
            metadata?
        } else {
            // Dictionary and packed columns do not use the field's value target.
            return Ok(None);
        };
        let size = metadata_size.or_else(|| {
            self.get_field_params(&field.name, &data_type)
                .minichunk_size
        });
        size.map(|size| {
            if size <= 0 {
                return Err(Error::invalid_input(format!(
                    "Field '{}' has {MINICHUNK_SIZE_META_KEY}={size}; expected a positive byte count",
                    field.name
                )));
            }
            Ok(size as u64)
        })
        .transpose()
    }
}

pub(crate) fn minichunk_size_from_metadata(field: &Field) -> Result<Option<i64>> {
    field.metadata.get(MINICHUNK_SIZE_META_KEY).map(|size| {
        size.parse().map_err(|_| Error::invalid_input(format!(
            "Field '{}' has {MINICHUNK_SIZE_META_KEY}='{size}'; expected a positive integer byte count",
            field.name
        )))
    }).transpose()
}

impl Default for CompressionParams {
    fn default() -> Self {
        Self::new()
    }
}

impl CompressionFieldParams {
    /// Merge another CompressionFieldParams, non-None values will override
    pub fn merge(&mut self, other: &Self) {
        if other.rle_threshold.is_some() {
            self.rle_threshold = other.rle_threshold;
        }
        if other.compression.is_some() {
            self.compression = other.compression.clone();
        }
        if other.compression_level.is_some() {
            self.compression_level = other.compression_level;
        }
        if other.bss.is_some() {
            self.bss = other.bss;
        }
        if other.alp.is_some() {
            self.alp = other.alp;
        }
        if other.axis_delta.is_some() {
            self.axis_delta = other.axis_delta;
        }
        if other.minichunk_size.is_some() {
            self.minichunk_size = other.minichunk_size;
        }
    }
}

/// Check if a name matches a pattern (supports wildcards)
fn matches_pattern(name: &str, pattern: &str) -> bool {
    if pattern == "*" {
        return true;
    }

    if let Some(prefix) = pattern.strip_suffix('*') {
        return name.starts_with(prefix);
    }

    if let Some(suffix) = pattern.strip_prefix('*') {
        return name.ends_with(suffix);
    }

    if pattern.contains('*') {
        // Simple glob pattern matching (only supports single * in middle)
        if let Some(pos) = pattern.find('*') {
            let prefix = &pattern[..pos];
            let suffix = &pattern[pos + 1..];
            return name.starts_with(prefix)
                && name.ends_with(suffix)
                && name.len() >= pattern.len() - 1;
        }
    }

    name == pattern
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_matching() {
        assert!(matches_pattern("user_id", "*_id"));
        assert!(matches_pattern("product_id", "*_id"));
        assert!(!matches_pattern("identity", "*_id"));

        assert!(matches_pattern("log_message", "log_*"));
        assert!(matches_pattern("log_level", "log_*"));
        assert!(!matches_pattern("message_log", "log_*"));

        assert!(matches_pattern("test_field_name", "test_*_name"));
        assert!(matches_pattern("test_column_name", "test_*_name"));
        assert!(!matches_pattern("test_name", "test_*_name"));

        assert!(matches_pattern("anything", "*"));
        assert!(matches_pattern("exact_match", "exact_match"));
    }

    #[test]
    fn test_field_params_merge() {
        let mut params = CompressionFieldParams::default();
        assert_eq!(params.rle_threshold, None);
        assert_eq!(params.compression, None);
        assert_eq!(params.compression_level, None);
        assert_eq!(params.bss, None);
        assert_eq!(params.alp, None);

        let other = CompressionFieldParams {
            rle_threshold: Some(0.3),
            compression: Some("lz4".to_string()),
            compression_level: None,
            bss: Some(BssMode::On),
            alp: Some(AlpMode::Off),
            axis_delta: None,
            minichunk_size: None,
        };

        params.merge(&other);
        assert_eq!(params.rle_threshold, Some(0.3));
        assert_eq!(params.compression, Some("lz4".to_string()));
        assert_eq!(params.compression_level, None);
        assert_eq!(params.bss, Some(BssMode::On));
        assert_eq!(params.alp, Some(AlpMode::Off));

        let another = CompressionFieldParams {
            rle_threshold: None,
            compression: Some("zstd".to_string()),
            compression_level: Some(3),
            bss: Some(BssMode::Auto),
            alp: Some(AlpMode::On),
            axis_delta: None,
            minichunk_size: None,
        };

        params.merge(&another);
        assert_eq!(params.rle_threshold, Some(0.3)); // Not overridden
        assert_eq!(params.compression, Some("zstd".to_string())); // Overridden
        assert_eq!(params.compression_level, Some(3)); // New value
        assert_eq!(params.bss, Some(BssMode::Auto)); // Overridden
        assert_eq!(params.alp, Some(AlpMode::On)); // Overridden
    }

    #[test]
    fn test_get_field_params() {
        let mut params = CompressionParams::new();

        // Set type-level params
        params.types.insert(
            "Int32".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.5),
                compression: Some("lz4".to_string()),
                ..Default::default()
            },
        );

        // Set column-level params
        params.columns.insert(
            "*_id".to_string(),
            CompressionFieldParams {
                rle_threshold: Some(0.3),
                compression: Some("zstd".to_string()),
                compression_level: Some(3),
                bss: None,
                alp: None,
                axis_delta: None,
                minichunk_size: None,
            },
        );

        // Test no match (should get default)
        let field_params = params.get_field_params("some_field", &DataType::Float32);
        assert_eq!(field_params.compression, None);
        assert_eq!(field_params.rle_threshold, None);

        // Test type match only
        let field_params = params.get_field_params("some_field", &DataType::Int32);
        assert_eq!(field_params.compression, Some("lz4".to_string())); // From type
        assert_eq!(field_params.rle_threshold, Some(0.5)); // From type

        // Test column override (pattern match)
        let field_params = params.get_field_params("user_id", &DataType::Int32);
        assert_eq!(field_params.compression, Some("zstd".to_string())); // From column
        assert_eq!(field_params.compression_level, Some(3)); // From column
        assert_eq!(field_params.rle_threshold, Some(0.3)); // From column (overrides type)
    }

    #[rstest::rstest]
    #[case::exact("feature_id", "feature_id", "feature*_id")]
    #[case::catch_all("feature_id", "feature_*", "*")]
    #[case::suffix("feature_id", "*_id", "f*")]
    #[case::infix("feature_id", "feat*_id", "feat*")]
    #[case::tie("feature_id", "fea*", "*_id")]
    #[case::unicode("🦀id", "*id", "🦀*")]
    fn test_column_match_priority(#[case] name: &str, #[case] winner: &str, #[case] other: &str) {
        let mut params = CompressionParams::new();
        let expected = CompressionFieldParams {
            compression: Some("zstd".into()),
            minichunk_size: Some(64 * 1024),
            ..Default::default()
        };
        let fallback = CompressionFieldParams {
            compression: Some("lz4".into()),
            minichunk_size: Some(4 * 1024),
            rle_threshold: Some(0.5),
            ..Default::default()
        };
        params.columns.insert(winner.into(), expected.clone());
        params.columns.insert(other.into(), fallback);

        assert_eq!(params.get_field_params(name, &DataType::Int64), expected);
    }
}
