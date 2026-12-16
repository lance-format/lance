// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The per-format rules behind [`FragReuseHistory`].
//!
//! Each format lives in its own module and implements [`FriImpl`]. The public
//! type frames records and delegates every format-specific decision here, so
//! a format can be read and tested without the others.
//!
//! [`FragReuseHistory`]: super::history::FragReuseHistory

pub(super) mod legacy;
pub(super) mod legacy_srid;
pub(super) mod tagged;

use std::fmt::Debug;

use super::history::{HistoryFormat, RetentionContext, StoredRecord};

/// One FRI format's rules over its records.
pub(super) trait FriImpl: Send + Sync + Debug {
    fn format(&self) -> HistoryFormat;

    fn records(&self) -> &[StoredRecord];

    /// Which records some index of `context` still needs, aligned with
    /// [`Self::records`]. Every record is interpretable: the public type
    /// refuses a history with an uninterpretable record before asking.
    fn retention(&self, context: &RetentionContext) -> Vec<bool>;
}
