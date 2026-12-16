// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use super::constants::*;
use crate::error::{Error, Result};

#[derive(Clone, Debug, PartialOrd, PartialEq, Eq, Ord)]
pub(super) struct JEntry {
    pub(super) type_code: u32,
    pub(super) length: u32,
}

impl JEntry {
    pub(super) fn decode_jentry(encoded: u32) -> Self {
        let type_code = encoded & JENTRY_TYPE_MASK;
        let length = encoded & JENTRY_OFF_LEN_MASK;
        Self { type_code, length }
    }

    pub(super) fn make_null_jentry() -> Self {
        Self {
            type_code: NULL_TAG,
            length: 0,
        }
    }

    pub(super) fn make_true_jentry() -> Self {
        Self {
            type_code: TRUE_TAG,
            length: 0,
        }
    }

    pub(super) fn make_false_jentry() -> Self {
        Self {
            type_code: FALSE_TAG,
            length: 0,
        }
    }

    pub(super) fn make_string_jentry(length: usize) -> Result<Self> {
        Self::with_length(STRING_TAG, length)
    }

    pub(super) fn make_number_jentry(length: usize) -> Result<Self> {
        Self::with_length(NUMBER_TAG, length)
    }

    pub(super) fn make_container_jentry(length: usize) -> Result<Self> {
        Self::with_length(CONTAINER_TAG, length)
    }

    pub(super) fn make_extension_jentry(length: usize) -> Result<Self> {
        Self::with_length(EXTENSION_TAG, length)
    }

    /// A JEntry of `type_code` for a payload of `length` bytes. The length
    /// has 28 bits; written without the check, a longer one spills into the
    /// type code and reads back as a value of another kind.
    fn with_length(type_code: u32, length: usize) -> Result<Self> {
        if length > JENTRY_OFF_LEN_MASK as usize {
            return Err(Error::Message(format!(
                "a JSONB payload of {length} bytes does not fit the {JENTRY_OFF_LEN_MASK} bytes a JEntry can describe"
            )));
        }
        Ok(Self {
            type_code,
            length: length as u32,
        })
    }

    pub(super) fn encoded(&self) -> u32 {
        self.type_code | self.length
    }
}

/// The header of a container with `tag` that holds `len` entries. The count
/// has 29 bits; written without the check, a larger one spills into the tag.
pub(super) fn container_header(tag: u32, len: usize) -> Result<u32> {
    if len > CONTAINER_HEADER_LEN_MASK as usize {
        return Err(Error::Message(format!(
            "a JSONB container of {len} entries does not fit the {CONTAINER_HEADER_LEN_MASK} a header can describe"
        )));
    }
    Ok(tag | len as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_payload_length_must_fit_the_jentry() {
        // The last length that fits, and the first that does not.
        let at_limit = JENTRY_OFF_LEN_MASK as usize;
        for make in [
            JEntry::make_string_jentry,
            JEntry::make_number_jentry,
            JEntry::make_container_jentry,
            JEntry::make_extension_jentry,
        ] {
            let jentry = make(at_limit).unwrap();
            assert_eq!(jentry.encoded() & JENTRY_TYPE_MASK, jentry.type_code);
            assert_eq!(jentry.encoded() & JENTRY_OFF_LEN_MASK, at_limit as u32);
            let error = make(at_limit + 1).unwrap_err();
            assert!(
                error.to_string().contains("does not fit"),
                "{make:?}: {error}"
            );
        }
    }

    #[test]
    fn test_entry_count_must_fit_the_header() {
        let at_limit = CONTAINER_HEADER_LEN_MASK as usize;
        assert_eq!(
            container_header(ARRAY_CONTAINER_TAG, at_limit).unwrap(),
            ARRAY_CONTAINER_TAG | at_limit as u32
        );
        let error = container_header(ARRAY_CONTAINER_TAG, at_limit + 1).unwrap_err();
        assert!(error.to_string().contains("does not fit"), "{error}");
    }
}
