// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::Error;

/// Why an action set failed to apply. [`From`] unwraps the inner error.
///
/// Only a [`Self::Rejected`] failure is replayed at the version the writer
/// read: if the set applies there, the failure is a conflict with a
/// concurrent commit. The other variants would recur on any version.
#[derive(Debug)]
pub enum ApplyError {
    /// The actions do not fit the table state they were applied to, though
    /// they might fit another version.
    ///
    /// Also covers a set inconsistent in itself, such as one with a duplicate
    /// local token; a replay of it fails too, so is harmless.
    Rejected {
        error: Error,
        /// The rejected step's index, or `None` when the manifest the steps
        /// built together was rejected.
        step: Option<usize>,
    },
    /// A capability apply lacks, such as an unknown data file version, an
    /// overlay or covering-index limit, or a lineage refresh that needs IO.
    Unsupported(Error),
    /// The caller omitted state apply needs, committed state is unreadable, or
    /// a step that cannot fail on valid input failed (a bug in apply).
    Internal(Error),
}

impl ApplyError {
    /// A rejection reported as [`Error::InvalidInput`].
    #[track_caller]
    pub(in crate::transaction::action) fn rejected(message: impl Into<String>) -> Self {
        Self::rejection(Error::invalid_input(message))
    }

    /// A rejection not yet attributed to a step.
    pub(in crate::transaction::action) fn rejection(error: Error) -> Self {
        Self::Rejected { error, step: None }
    }

    /// Attribute a rejection to `step`, the one being applied.
    pub(in crate::transaction::action) fn in_step(self, step: usize) -> Self {
        match self {
            Self::Rejected { error, step: None } => Self::Rejected {
                error,
                step: Some(step),
            },
            other => other,
        }
    }
}

impl From<ApplyError> for Error {
    fn from(error: ApplyError) -> Self {
        match error {
            ApplyError::Rejected { error, .. }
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
            ApplyError::rejection(Error::invalid_input("rejected")),
            ApplyError::Unsupported(Error::not_supported("unsupported")),
            ApplyError::Internal(Error::internal("internal")),
        ] {
            let expected = format!(
                "{:?}",
                match &error {
                    ApplyError::Rejected { error: inner, .. }
                    | ApplyError::Unsupported(inner)
                    | ApplyError::Internal(inner) => inner,
                }
            );
            assert_eq!(format!("{:?}", Error::from(error)), expected);
        }
    }
}
