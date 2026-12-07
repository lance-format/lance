// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::Error;

/// Why an action set failed to apply.
///
/// Apply runs on state the commit path loaded ahead of it and does no IO, so
/// nearly every failure is a [`Self::Rejected`]: the actions do not fit the
/// version they were applied to. Each variant holds the error the caller
/// sees, which [`From`] hands over unchanged, so callers that never look at
/// the classification see the same [`Error`] kind, even where that kind
/// reads oddly for the variant (an [`Error::InvalidInput`] inside
/// [`Self::Internal`], say).
///
/// Only a [`Self::Rejected`] failure is eligible for replay against the
/// version the writer read: if the set applies there, the failure is a
/// conflict with a concurrent commit rather than a mistake in the set. The
/// other variants say nothing about fit, so a replay could not turn them
/// into a conflict.
#[derive(Debug)]
pub enum ApplyError {
    /// The actions do not fit the table state they were applied to. Applied
    /// to another version, they might.
    ///
    /// Also covers a set that is inconsistent in itself, whatever it is
    /// applied to: a duplicate or unbound local token, an exhausted id
    /// counter, a wrong child count. Replaying such a set at the read version
    /// is harmless, since it fails there too.
    Rejected(Error),
    /// A capability apply lacks: the table uses a format or feature this
    /// version of Lance cannot maintain (an unknown data file or fragment
    /// reuse history version), the set hits an overlay or covering-index
    /// limit, a lineage refresh would need IO, or the build asks for stable
    /// row ids on a table created without them.
    Unsupported(Error),
    /// The caller did not supply something apply needs (the read version's
    /// manifest, a preloaded external fragment reuse history), or committed
    /// state apply has to decode is unreadable (the fragment reuse history,
    /// MemWAL details, sticky feature flags, row id sequences), or a step that
    /// cannot fail on valid input fails anyway, a bug in apply.
    Internal(Error),
}

impl ApplyError {
    /// A rejection reported as [`Error::InvalidInput`].
    #[track_caller]
    pub(in crate::transaction::action) fn rejected(message: impl Into<String>) -> Self {
        Self::Rejected(Error::invalid_input(message))
    }
}

impl From<ApplyError> for Error {
    fn from(error: ApplyError) -> Self {
        match error {
            ApplyError::Rejected(error)
            | ApplyError::Unsupported(error)
            | ApplyError::Internal(error) => error,
        }
    }
}

pub(in crate::transaction::action) type ApplyResult<T> = std::result::Result<T, ApplyError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_an_apply_error_hands_over_the_error_it_wraps() {
        for error in [
            ApplyError::Rejected(Error::invalid_input("rejected")),
            ApplyError::Unsupported(Error::not_supported("unsupported")),
            ApplyError::Internal(Error::internal("internal")),
        ] {
            let expected = format!(
                "{:?}",
                match &error {
                    ApplyError::Rejected(inner)
                    | ApplyError::Unsupported(inner)
                    | ApplyError::Internal(inner) => inner,
                }
            );
            assert_eq!(format!("{:?}", Error::from(error)), expected);
        }
    }
}
