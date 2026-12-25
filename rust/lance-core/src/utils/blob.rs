// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::{Error, Result};

/// Validate a Managed descriptor's object-relative path and known byte range.
pub fn validate_managed_reference(uri: &str, position: u64, size: u64) -> Result<()> {
    if uri.is_empty()
        || uri.starts_with('/')
        || uri.ends_with('/')
        || uri.contains("://")
        || uri.contains('\\')
        || uri.bytes().any(|byte| byte.is_ascii_control())
        || uri
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(Error::invalid_input(format!(
            "Managed blob_uri must be a non-empty canonical relative object path, got {uri:?}"
        )));
    }
    position.checked_add(size).ok_or_else(|| {
        Error::invalid_input(format!(
            "Managed blob range overflows u64: position={position}, size={size}"
        ))
    })?;
    Ok(())
}

/// Validate the payload namespace after checking the canonical relative path.
/// Pass the resolved base layout when available. Standalone file encoders
/// have no table manifest and accept either sidecar layout with `None`.
/// Ordinary reads still accept older descriptors outside this namespace.
///
/// ```
/// use lance_core::utils::blob::validate_managed_payload_path;
/// assert!(validate_managed_payload_path("_blobs/value.blob", Some(true)).is_ok());
/// ```
pub fn validate_managed_payload_path(uri: &str, is_dataset_root: Option<bool>) -> Result<()> {
    let mut parts = uri.split('/');
    let first = parts.next().unwrap_or_default();
    let remaining = parts.clone().count();
    let name = parts.next_back().unwrap_or_default();
    let allowed = if first == "_blobs" {
        name.strip_suffix(".blob")
            .is_some_and(|stem| !stem.is_empty())
            || (remaining == 3
                && name
                    .strip_suffix(".payload")
                    .is_some_and(|stem| !stem.is_empty()))
    } else {
        let dataset_sidecar = first == "data" && remaining == 2;
        let base_sidecar = !first.starts_with('_') && remaining == 1;
        ((is_dataset_root != Some(false) && dataset_sidecar)
            || (is_dataset_root != Some(true) && base_sidecar))
            && name.strip_suffix(".blob").is_some_and(|id| {
                id.len() == 32 && id.contains('1') && id.bytes().all(|b| matches!(b, b'0' | b'1'))
            })
    };
    if !allowed {
        return Err(Error::invalid_input(format!(
            "Managed blob_uri {uri:?} is outside the allowed payload namespace"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case("")]
    #[case("/data/a.blob")]
    #[case("data/../a.blob")]
    #[case("data/./a.blob")]
    #[case("data//a.blob")]
    #[case("data/a\0.blob")]
    #[case("data/a\x7f.blob")]
    #[case("data/a.blob/")]
    #[case("s3://bucket/a.blob")]
    #[case("data\\a.blob")]
    fn managed_paths_reject_noncanonical_references(#[case] uri: &str) {
        let error = validate_managed_reference(uri, 0, 1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("Managed blob_uri"));
    }

    #[test]
    fn managed_ranges_preserve_empty_values_and_reject_overflow() {
        assert!(validate_managed_reference("data/a.blob", u64::MAX, 0).is_ok());
        let error = validate_managed_reference("data/a.blob", u64::MAX, 1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("position=18446744073709551615, size=1")
        );
    }

    #[rstest]
    #[case(true, "data/stem/10000000000000000000000000000000.blob")]
    #[case(false, "stem/10000000000000000000000000000000.blob")]
    fn sidecar_layout_matches_resolved_base(#[case] dataset_root: bool, #[case] uri: &str) {
        validate_managed_payload_path(uri, Some(dataset_root)).unwrap();
        validate_managed_payload_path(uri, None).unwrap();
        let error = validate_managed_payload_path(uri, Some(!dataset_root)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("outside the allowed payload namespace")
        );
    }
}
