// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Discover numeric settings without materializing caller-owned configuration.

use serde::de::{Error as _, IgnoredAny};
use std::borrow::Cow;

use super::FtsMemoryLimit;

// Even Unicode-escaped spellings of the recognized ASCII names fit here.
const MAX_KEY_BYTES: usize = 256;
const MAX_NUMBER_BYTES: usize = 64;
// Match the full configuration tree parser's recursion limit. IgnoredAny uses
// a heap stack for containers, so check depth before asking it to skip values.
const MAX_DEPTH: usize = 128;

fn whitespace(input: &str) -> &str {
    input.trim_start_matches([' ', '\t', '\r', '\n'])
}

fn check_depth(input: &str) -> serde_json::Result<()> {
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    for byte in input.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > MAX_DEPTH {
                        return Err(serde_json::Error::custom(
                            "index parameter preflight recursion limit exceeded",
                        ));
                    }
                }
                b'}' | b']' => {
                    depth = depth.checked_sub(1).ok_or_else(|| {
                        serde_json::Error::custom("unexpected closing index parameter delimiter")
                    })?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// Borrow each value, and decode only short keys. Skipping a long key as
// IgnoredAny validates its escapes without serde_json's decoded-key scratch.
fn fields<'a>(
    input: &'a str,
    mut visit: impl FnMut(&str, &'a str) -> serde_json::Result<()>,
) -> serde_json::Result<()> {
    check_depth(input)?;
    let mut rest = whitespace(input)
        .strip_prefix('{')
        .ok_or_else(|| serde_json::Error::custom("index parameters must be a JSON object"))?;
    rest = whitespace(rest);
    if let Some(tail) = rest.strip_prefix('}') {
        return if whitespace(tail).is_empty() {
            Ok(())
        } else {
            Err(serde_json::Error::custom("trailing index parameters"))
        };
    }
    loop {
        // A stream gives the raw token boundary without constructing its value.
        let mut key = serde_json::Deserializer::from_str(rest).into_iter::<IgnoredAny>();
        key.next()
            .ok_or_else(|| serde_json::Error::custom("missing index parameter key"))??;
        let key_end = key.byte_offset();
        let raw_key = &rest[..key_end];
        if !raw_key.starts_with('"') {
            return Err(serde_json::Error::custom(
                "index parameter keys must be strings",
            ));
        }
        rest = whitespace(&rest[key_end..])
            .strip_prefix(':')
            .ok_or_else(|| serde_json::Error::custom("missing index parameter colon"))?;
        rest = whitespace(rest);
        let mut value = serde_json::Deserializer::from_str(rest).into_iter::<IgnoredAny>();
        value
            .next()
            .ok_or_else(|| serde_json::Error::custom("missing index parameter value"))??;
        let value_end = value.byte_offset();
        if raw_key.len() <= MAX_KEY_BYTES {
            let key = if raw_key.contains('\\') {
                Cow::Owned(serde_json::from_str::<String>(raw_key)?)
            } else {
                Cow::Borrowed(&raw_key[1..raw_key.len() - 1])
            };
            visit(&key, &rest[..value_end])?;
        }
        rest = whitespace(&rest[value_end..]);
        if let Some(tail) = rest.strip_prefix('}') {
            if !whitespace(tail).is_empty() {
                return Err(serde_json::Error::custom("trailing index parameters"));
            }
            return Ok(());
        }
        rest = whitespace(rest.strip_prefix(',').ok_or_else(|| {
            serde_json::Error::custom("missing index parameter comma or closing brace")
        })?);
    }
}

impl FtsMemoryLimit {
    /// Read the legacy MiB setting with bounded parsing scratch before admission.
    ///
    /// Both `memory_limit` and `worker_memory_limit_mb` are accepted; specifying
    /// either more than once is an error, including explicit nulls. Unrelated
    /// values are skipped without decoding strings or building trees, and key
    /// decoding uses bounded scratch. Full validation still follows admission.
    ///
    /// ```
    /// use lance_index_core::resources::FtsMemoryLimit;
    /// let limit = FtsMemoryLimit::parse(r#"{"worker_memory_limit_mb":16}"#)?;
    /// assert_eq!(limit.memory_limit_mb, Some(16));
    /// # Ok::<(), serde_json::Error>(())
    /// ```
    pub fn parse(input: &str) -> serde_json::Result<Self> {
        let mut seen = false;
        let mut memory_limit_mb = None;
        fields(input, |key, value| {
            if key == "memory_limit" || key == "worker_memory_limit_mb" {
                if seen {
                    return Err(serde_json::Error::duplicate_field("memory_limit"));
                }
                seen = true;
                if value.len() > MAX_NUMBER_BYTES {
                    return Err(serde_json::Error::custom(
                        "FTS memory_limit must be a non-negative integer fitting usize, or null",
                    ));
                }
                memory_limit_mb = serde_json::from_str(value)?;
            }
            Ok(())
        })?;
        Ok(Self { memory_limit_mb })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rstest::rstest]
    #[case::missing(r#"{"other":{"memory_limit":99}}"#, None)]
    #[case::canonical(r#"{"memory_limit":16}"#, Some(16))]
    #[case::alias(r#"{"worker_memory_limit_mb":32}"#, Some(32))]
    #[case::null(r#"{"memory_limit":null}"#, None)]
    #[case::escaped(r#"{"\u006demory_limit":16}"#, Some(16))]
    #[case::escaped_alias(r#"{"worker_memory_limit_m\u0062":32}"#, Some(32))]
    #[case::nested(r#"{"other":[{"memory_limit":99},"}\\\""],"memory_limit":4}"#, Some(4))]
    #[case::unknown_prefix(r#"{"memory_limit_extra":99,"memory_limit":4}"#, Some(4))]
    #[case::zero(r#"{"memory_limit":0}"#, Some(0))]
    fn fts_preflight_matches_serde(#[case] input: &str, #[case] expected: Option<usize>) {
        assert_eq!(
            FtsMemoryLimit::parse(input).unwrap().memory_limit_mb,
            expected
        );
        assert_eq!(
            serde_json::from_str::<FtsMemoryLimit>(input)
                .unwrap()
                .memory_limit_mb,
            expected
        );
    }

    #[rstest::rstest]
    #[case::duplicate(r#"{"memory_limit":1,"memory_limit":2}"#)]
    #[case::duplicate_null(r#"{"memory_limit":null,"worker_memory_limit_mb":2}"#)]
    #[case::duplicate_escaped(r#"{"memory_limit":1,"\u006demory_limit":2}"#)]
    #[case::negative(r#"{"memory_limit":-1}"#)]
    #[case::float(r#"{"memory_limit":1.0}"#)]
    #[case::string(r#"{"memory_limit":"16"}"#)]
    #[case::overflow(r#"{"memory_limit":18446744073709551616}"#)]
    #[case::trailing(r#"{"memory_limit":1} true"#)]
    #[case::invalid_unknown_value(r#"{"unknown":[1,]}"#)]
    #[case::invalid_key(r#"{"\uXXXX":1}"#)]
    #[case::missing_value(r#"{"unknown":}"#)]
    #[case::trailing_comma(r#"{"unknown":1,}"#)]
    fn fts_preflight_rejects_invalid_options(#[case] input: &str) {
        assert!(serde_json::from_str::<FtsMemoryLimit>(input).is_err());
        assert!(FtsMemoryLimit::parse(input).is_err());
    }

    #[test]
    fn preflight_preserves_inter_token_whitespace() {
        let space = " ".repeat(1024);
        let input = format!(" \n{{\"memory_limit\"{space}:16{space},\"other\"{space}:2{space}}}\n");
        assert_eq!(
            FtsMemoryLimit::parse(&input).unwrap().memory_limit_mb,
            Some(16)
        );
    }

    #[test]
    fn preflight_bounds_ignored_container_stack() {
        let input = format!("{{\"padding\":{}0{}}}", "[".repeat(4096), "]".repeat(4096));
        let error = FtsMemoryLimit::parse(&input).err().unwrap();
        assert!(error.to_string().contains("recursion limit"));
    }
}
