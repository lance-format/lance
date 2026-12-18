// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::{Error, Result};

/// What reading some rows of a file loads, estimated from its metadata.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReadEstimate {
    /// Bytes on disk.
    pub bytes: u64,
    /// Bytes the rows take once decoded. Pages of unknown decoded size count
    /// their bytes on disk as a placeholder.
    pub decoded_bytes: u64,
    /// The part of `bytes` of unknown decoded size, counted at its size on
    /// disk in `decoded_bytes`.
    pub unknown_bytes: u64,
}

impl ReadEstimate {
    /// The bytes the read brings into memory: what it loads plus what it
    /// decodes, as admission charges them.
    pub fn total_bytes(&self) -> u64 {
        self.bytes + self.decoded_bytes
    }

    /// The decoded bytes already sized, excluding the unknown bytes' placeholder.
    pub fn known_decoded_bytes(&self) -> u64 {
        self.decoded_bytes.saturating_sub(self.unknown_bytes)
    }

    fn try_add(self, other: Self) -> Result<Self> {
        let overflow = || {
            Error::invalid_input(format!(
                "Read estimate exceeds u64 bytes when combining {self:?} and {other:?}"
            ))
        };
        let bytes = self.bytes.checked_add(other.bytes).ok_or_else(&overflow)?;
        let decoded_bytes = self
            .decoded_bytes
            .checked_add(other.decoded_bytes)
            .ok_or_else(&overflow)?;
        // Admission charges the encoded and decoded sides together.
        bytes.checked_add(decoded_bytes).ok_or_else(&overflow)?;
        let unknown_bytes = self
            .unknown_bytes
            .checked_add(other.unknown_bytes)
            .ok_or_else(overflow)?;
        Ok(Self {
            bytes,
            decoded_bytes,
            unknown_bytes,
        })
    }
}

impl std::ops::Add for ReadEstimate {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            bytes: self.bytes + other.bytes,
            decoded_bytes: self.decoded_bytes + other.decoded_bytes,
            unknown_bytes: self.unknown_bytes + other.unknown_bytes,
        }
    }
}

impl std::iter::Sum for ReadEstimate {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |sum, estimate| sum + estimate)
    }
}

/// Estimates of the same read for admission before and after decode feedback.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadEstimates {
    /// Metadata estimate, retaining all unknown bytes for scan feedback.
    pub baseline: ReadEstimate,
    /// Initial estimate when at least one unknown field has a width estimate.
    /// This replaces those fields' placeholders and retains any other unknowns.
    pub with_widths: Option<ReadEstimate>,
}

impl From<ReadEstimate> for ReadEstimates {
    fn from(baseline: ReadEstimate) -> Self {
        Self {
            baseline,
            with_widths: None,
        }
    }
}

impl ReadEstimates {
    /// Estimate for an admission whose scan has no decode feedback yet.
    pub fn initial(self) -> ReadEstimate {
        self.with_widths.unwrap_or(self.baseline)
    }

    /// Combine independent reads, including metadata-only estimates on both sides.
    pub fn try_add(self, other: Self) -> Result<Self> {
        let baseline = self.baseline.try_add(other.baseline)?;
        let with_widths = if self.with_widths.is_some() || other.with_widths.is_some() {
            Some(self.initial().try_add(other.initial())?)
        } else {
            None
        };
        Ok(Self {
            baseline,
            with_widths,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ReadEstimate;

    #[test]
    fn total_bytes_counts_the_read_and_its_decoded_copy() {
        let estimate = ReadEstimate {
            bytes: 3,
            decoded_bytes: 5,
            unknown_bytes: 1,
        };
        assert_eq!(estimate.total_bytes(), 8);
    }
}
