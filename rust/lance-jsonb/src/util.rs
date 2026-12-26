// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

use super::constants::*;
use super::error::Error;
use super::error::ParseErrorCode;

#[allow(clippy::zero_prefixed_literal)]
static HEX: [u8; 256] = {
    const __: u8 = 255; // not a hex digit
    [
        //   1   2   3   4   5   6   7   8   9   A   B   C   D   E   F
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 0
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 1
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 2
        00, 01, 02, 03, 04, 05, 06, 07, 08, 09, __, __, __, __, __, __, // 3
        __, 10, 11, 12, 13, 14, 15, __, __, __, __, __, __, __, __, __, // 4
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 5
        __, 10, 11, 12, 13, 14, 15, __, __, __, __, __, __, __, __, __, // 6
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 7
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 8
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // 9
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // A
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // B
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // C
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // D
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // E
        __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, __, // F
    ]
};

pub fn parse_string(data: &[u8], len: usize, idx: &mut usize) -> Result<String, Error> {
    parse_string_with_mode(data, len, idx, false)
}

pub fn parse_string_with_mode(
    mut data: &[u8],
    len: usize,
    idx: &mut usize,
    legacy_unpaired_high_surrogate: bool,
) -> Result<String, Error> {
    let mut buf = Vec::with_capacity(len);
    let mut str_buf = String::with_capacity(4);
    while !data.is_empty() {
        *idx += 1;
        let byte = data[0];
        if byte == b'\\' {
            data = &data[1..];
            data = parse_escaped_string(data, idx, &mut str_buf, legacy_unpaired_high_surrogate)?;
            buf.extend_from_slice(str_buf.as_bytes());
            str_buf.clear();
        } else {
            buf.push(byte);
            data = &data[1..];
        }
    }
    String::from_utf8(buf).map_err(|_| Error::Syntax(ParseErrorCode::InvalidStringValue, *idx))
}

fn parse_escaped_string<'a>(
    mut data: &'a [u8],
    idx: &mut usize,
    str_buf: &mut String,
    legacy_unpaired_high_surrogate: bool,
) -> Result<&'a [u8], Error> {
    if data.is_empty() {
        return Err(Error::Syntax(
            ParseErrorCode::UnexpectedEndOfHexEscape,
            *idx,
        ));
    }

    let byte = data[0];
    *idx += 1;
    data = &data[1..];
    match byte {
        b'\\' => str_buf.push(BS),
        b'"' => str_buf.push(QU),
        b'/' => str_buf.push(SD),
        b'b' => str_buf.push(BB),
        b'f' => str_buf.push(FF),
        b'n' => str_buf.push(NN),
        b'r' => str_buf.push(RR),
        b't' => str_buf.push(TT),
        b'u' => {
            let escape = parse_unicode_escape(data, idx)?;
            // What follows once the character, and a low surrogate after it,
            // have been consumed.
            let mut rest = escape.rest;
            let c = match escape.value {
                0xDC00..=0xDFFF => {
                    // Low surrogate without preceding high surrogate
                    escape.keep_written(str_buf);
                    return Ok(escape.rest);
                }

                // Non-BMP characters are encoded as a sequence of two hex
                // escapes, representing UTF-16 surrogates.
                n1 @ 0xD800..=0xDBFF => {
                    // High surrogate - check for following low surrogate
                    let Some(after) = escape.rest.strip_prefix(b"\\u") else {
                        escape.keep_written(str_buf);
                        return Ok(escape.rest);
                    };
                    let saved_idx = *idx;
                    *idx += 2;
                    let low = parse_unicode_escape(after, idx)?;
                    let n2 = low.value;
                    if !(0xDC00..=0xDFFF).contains(&n2) {
                        if legacy_unpaired_high_surrogate {
                            escape.keep_written(str_buf);
                            low.keep_written(str_buf);
                            return Ok(low.rest);
                        }
                        *idx = saved_idx;
                        escape.keep_written(str_buf);
                        return Ok(escape.rest);
                    }
                    rest = low.rest;

                    #[allow(clippy::precedence)]
                    let n = (((n1 - 0xD800) << 10) | (n2 - 0xDC00)) + 0x1_0000;

                    match char::from_u32(n) {
                        Some(ch) => ch,
                        None => {
                            // Preserve the original escape sequences
                            escape.keep_written(str_buf);
                            low.keep_written(str_buf);
                            return Ok(low.rest);
                        }
                    }
                }

                // Regular Unicode code points
                n => match char::from_u32(n) {
                    Some(ch) => ch,
                    None => {
                        escape.keep_written(str_buf);
                        return Ok(escape.rest);
                    }
                },
            };
            str_buf.push(c);
            data = rest;
        }
        other => return Err(Error::Syntax(ParseErrorCode::InvalidEscaped(other), *idx)),
    }
    Ok(data)
}

/// One `u` escape: the text after its `\u`, the value that text denotes and
/// the input that follows it.
struct UnicodeEscape<'a> {
    /// A UTF-16 code unit for `\uXXXX`; a code point for `\u{X}`.
    value: u32,
    /// What follows the escape.
    rest: &'a [u8],
    /// The escape as written, without the leading `\u`.
    written: &'a [u8],
}

impl UnicodeEscape<'_> {
    /// Keeps an escape that denotes no character as it was written.
    #[inline]
    fn keep_written(&self, str_buf: &mut String) {
        str_buf.push('\\');
        str_buf.push('u');
        str_buf.extend(self.written.iter().map(|byte| char::from(*byte)));
    }
}

/// Parse the text after the `u` of one unicode escape sequence.
///
/// This helper function handles both standard `\uXXXX` and extended
/// `\u{X}` to `\u{XXXXXX}` formats. A braced escape that is empty, longer
/// than six digits or not closed is an error; a value that is no character
/// is left to the caller, as with the four-digit form.
#[inline]
fn parse_unicode_escape<'a>(data: &'a [u8], idx: &mut usize) -> Result<UnicodeEscape<'a>, Error> {
    if data.first() == Some(&b'{') {
        let body = &data[1..data.len().min(MAX_UNICODE_ESCAPE_DIGITS + 2)];
        let Some(digits) = body.iter().position(|&byte| byte == b'}') else {
            return Err(Error::Syntax(
                ParseErrorCode::UnexpectedEndOfHexEscape,
                *idx,
            ));
        };
        if digits == 0 {
            return Err(Error::Syntax(
                ParseErrorCode::UnexpectedEndOfHexEscape,
                *idx,
            ));
        }
        let written = &data[..digits + 2];
        let mut value = 0u32;
        for &digit in &body[..digits] {
            let Some(hex) = decode_hex_val(digit) else {
                return Err(Error::Syntax(ParseErrorCode::InvalidHex(digit), *idx));
            };
            value = (value << 4) | u32::from(hex);
        }
        *idx += written.len();
        return Ok(UnicodeEscape {
            value,
            rest: &data[written.len()..],
            written,
        });
    }
    if data.len() < UNICODE_LEN {
        return Err(Error::Syntax(
            ParseErrorCode::UnexpectedEndOfHexEscape,
            *idx,
        ));
    }
    let written = &data[..UNICODE_LEN];
    let value = u32::from(decode_hex_escape(written, idx)?);
    *idx += UNICODE_LEN;
    Ok(UnicodeEscape {
        value,
        rest: &data[UNICODE_LEN..],
        written,
    })
}

#[inline]
fn decode_hex_val(val: u8) -> Option<u16> {
    let n = HEX[val as usize] as u16;
    if n == 255 { None } else { Some(n) }
}

#[inline]
fn decode_hex_escape(numbers: &[u8], idx: &usize) -> Result<u16, Error> {
    let mut n = 0;
    for number in numbers {
        if let Some(hex) = decode_hex_val(*number) {
            n = (n << 4) + hex;
        } else {
            return Err(Error::Syntax(ParseErrorCode::InvalidHex(*number), *idx));
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::fmt::Write;

    #[test]
    fn test_parse_string() {
        // Test cases with expected results
        let test_cases = vec![
            // Basic strings
            ("hello", "hello"),
            ("", ""),
            ("123", "123"),
            // Escaped characters
            (r#"hello\nworld"#, "hello\nworld"),
            (r#"\"\\\b\f\n\r\t"#, "\"\\\u{8}\u{c}\n\r\t"),
            (r#"escaped \"quotes\""#, "escaped \"quotes\""),
            (r#"forward\/slash"#, "forward/slash"),
            // Unicode escapes - Basic
            (r#"\u0041\u0042\u0043"#, "ABC"),
            (r#"Unicode: \u00A9 \u00AE"#, "Unicode: © ®"),
            // Unicode escapes - Braces syntax
            (r#"\u{0041}\u{0042}\u{0043}"#, "ABC"),
            (r#"Unicode: \u{00A9} \u{00AE}"#, "Unicode: © ®"),
            // Unicode escapes - Surrogate pairs
            (r#"\uD834\uDD1E"#, "𝄞"),     // G-clef (musical symbol)
            (r#"\u{D834}\u{DD1E}"#, "𝄞"), // Same with braces
            // Unpaired high surrogates followed by valid escapes
            (r#"\uD800\u0041"#, r#"\uD800A"#),
            (r#"\uD800\uD834\uDD1E"#, "\\uD800𝄞"),
            (r#"\uD800\uD801\uD834\uDD1E"#, "\\uD800\\uD801𝄞"),
            (r#"\uD800\u{1F600}"#, "\\uD800😀"),
            (r#"\u{D800}\u{41}"#, r#"\u{D800}A"#),
            // Mixed content
            (r#"Mixed: \u0041\n\t\"test\""#, "Mixed: A\n\t\"test\""),
            (r#"CJK: \u4E2D\u6587"#, "CJK: 中文"),
            // Edge cases
            (r#"\u007F"#, "\u{7F}"), // DEL character
            (r#"\u0000"#, "\u{0}"),  // NULL character
        ];

        // Run all test cases
        for (input, expected) in test_cases {
            let input_bytes = input.as_bytes();
            let mut idx = 0;
            let result = parse_string(input_bytes, input_bytes.len(), &mut idx);

            assert!(result.is_ok(), "Failed to parse valid string: {}", input);
            assert_eq!(
                result.unwrap(),
                expected,
                "Incorrect parsing result for: {}",
                input
            );
            assert_eq!(
                idx,
                input_bytes.len(),
                "Index not advanced correctly for: {}",
                input
            );
        }

        // Error cases
        let error_cases = vec![
            // Invalid escape sequence
            r#"\z"#,
            // Incomplete Unicode escape
            r#"\u123"#,
            // Invalid hex in Unicode escape
            r#"\uGHIJ"#,
        ];

        for input in error_cases {
            let input_bytes = if let Ok(s) = std::str::from_utf8(input.as_ref()) {
                s.as_bytes()
            } else {
                input.as_ref()
            };
            let mut idx = 0;
            let result = parse_string(input_bytes, input_bytes.len(), &mut idx);
            assert!(
                result.is_err(),
                "Expected error for invalid input: {:?}",
                input_bytes
            );
        }
    }

    proptest! {
        /// Property-based test for parse_string using randomly generated strings
        ///
        /// This test generates:
        /// 1. Regular ASCII strings
        /// 2. Strings with escaped characters
        /// 3. Strings with Unicode characters including CJK
        /// 4. Strings with Unicode escape sequences
        #[test]
        fn proptest_parse_string(
            // Generate regular ASCII strings
            s1 in r#"[a-zA-Z0-9 ]{0,50}"#,
            // Generate strings with standard JSON escape sequences
            s2 in r#"(\\[\"\\\/bfnrt]){0,10}"#,
            // Generate Unicode characters including CJK
            s3 in prop::collection::vec(prop::char::range('\u{0020}', '\u{FFFF}'), 0..20).prop_map(|chars| chars.into_iter().collect::<String>()),
            // Generate valid Unicode escape sequences
            s4 in prop::collection::vec(0u16..0xD800, 0..5).prop_map(|nums| {
                nums.into_iter()
                    .fold(String::new(), |mut output, b| {
                        let _ = write!(output, r#"\u{:04X}"#, b);
                        output
                    })
            }),
            // Generate valid Unicode surrogate pairs
            s5 in prop::collection::vec((0xD800u16..0xDC00, 0xDC00u16..0xE000), 0..3).prop_map(|pairs| {
                pairs.into_iter()
                    .fold(String::new(), |mut output, (high, low)| {
                        let _ = write!(output, r#"\u{:04X}\u{:04X}"#, high, low);
                        output
                    })
            }),
        ) {
            // Combine all generated strings
            let combined = format!("{}{}{}{}{}", s1, s2, s3, s4, s5);

            // Skip empty strings as they're already tested in the unit tests
            prop_assume!(!combined.is_empty());

            // Convert to a properly escaped JSON string
            let json_string = serde_json::to_string(&combined).unwrap();
            // Remove the surrounding quotes that serde_json adds
            let json_content = &json_string[1..json_string.len()-1];

            // Parse the string using our function
            let input_bytes = json_content.as_bytes();
            let mut idx = 0;
            let result = parse_string(input_bytes, input_bytes.len(), &mut idx);

            // Verify parsing succeeded and produced the expected result
            prop_assert!(result.is_ok(), "Failed to parse valid string: {}", json_content);
            prop_assert_eq!(result.unwrap(), combined, "Incorrect parsing result");
            prop_assert_eq!(idx, input_bytes.len(), "Index not advanced correctly");
        }

        /// Property-based test for parse_string with focus on edge cases
        ///
        /// This test specifically targets edge cases like:
        /// 1. Strings with many escape sequences
        /// 2. Very long strings
        /// 3. Strings with complex Unicode patterns
        #[test]
        fn proptest_parse_string_edge_cases(
            // Generate strings with many escape sequences
            heavy_escapes in prop::collection::vec(
                prop::sample::select(vec![r#"\\"#, r#"\""#, r#"\n"#, r#"\t"#, r#"\b"#, r#"\f"#, r#"\r"#, r#"\/"#, r#"\u0020"#, r#"\u00A9"#]),
                1..100
            ).prop_map(|v| v.join("")),

            // Generate long regular strings
            long_string in r#"[a-zA-Z0-9 ]{100,500}"#,

            // Generate strings with repeating Unicode patterns
            unicode_pattern in prop::collection::vec(
                prop::sample::select(vec![
                    // ASCII
                    "ABC",
                    // Emoji
                    "😀😁😂",
                    // CJK
                    "中文日本語",
                    // Mixed scripts
                    "Latin Кириллица العربية",
                    // Unicode escapes
                    r#"\u0041\u0042\u0043"#,
                    // Surrogate pairs
                    r#"\uD834\uDD1E\uD834\uDD1F"#
                ]),
                1..10
            ).prop_map(|v| v.join("")),
        ) {
            // Test each generated string separately
            for test_str in [heavy_escapes, long_string, unicode_pattern] {
                // Skip empty strings
                if test_str.is_empty() {
                    continue;
                }

                // Convert to a properly escaped JSON string
                let json_string = serde_json::to_string(&test_str).unwrap();
                // Remove the surrounding quotes
                let json_content = &json_string[1..json_string.len()-1];

                // Parse the string
                let input_bytes = json_content.as_bytes();
                let mut idx = 0;
                let result = parse_string(input_bytes, input_bytes.len(), &mut idx);

                // Verify parsing
                prop_assert!(result.is_ok(), "Failed to parse valid string: {}", json_content);
                prop_assert_eq!(result.unwrap(), test_str, "Incorrect parsing result");
                prop_assert_eq!(idx, input_bytes.len(), "Index not advanced correctly");
            }
        }
    }
}
