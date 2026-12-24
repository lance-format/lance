// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Raw access to a manifest's flag words, for tests that need a manifest no
//! writer would produce: one with unknown or inconsistent features.

use super::Feature;
use crate::format::Manifest;

/// The lowest feature flag bit this build does not know.
pub const UNKNOWN_FEATURE_MASK: u64 = 1 << Feature::KNOWN.len();

impl Manifest {
    #[doc(hidden)]
    pub fn reader_feature_word(&self) -> u64 {
        self.feature_set.reader
    }

    #[doc(hidden)]
    pub fn writer_feature_word(&self) -> u64 {
        self.feature_set.writer
    }

    /// Bypasses the checks a [`FeatureSet`](super::FeatureSet) otherwise guarantees.
    #[doc(hidden)]
    pub fn reader_feature_word_mut(&mut self) -> &mut u64 {
        &mut self.feature_set.reader
    }

    /// Bypasses the checks a [`FeatureSet`](super::FeatureSet) otherwise guarantees.
    #[doc(hidden)]
    pub fn writer_feature_word_mut(&mut self) -> &mut u64 {
        &mut self.feature_set.writer
    }
}
